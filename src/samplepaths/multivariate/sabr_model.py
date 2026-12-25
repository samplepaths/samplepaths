"""SABR model."""

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from .._compat import override
from .._times import steps_from_zero
from ..utils.validation import (
    check_nonnegative_number,
    check_numeric,
    check_positive_number,
)
from ._sabr_model.euler import euler_forwards
from .vector_process import VectorProcess

#: Smallest number of realizations worth a thread when the forward advances
#: step by step: with fewer, the threads compete for the interpreter.
_PATHS_PER_WORKER = 5000


class SABRModel(VectorProcess):
    r"""SABR model.

    .. image:: /_static/sabr_model.png
        :scale: 50%

    A forward price or rate :math:`F_t` with a random volatility
    :math:`\sigma_t` (Hagan, Kumar, Lesniewski and Woodward, 2002):

    .. math::

        dF_t &= \sigma_t F_t^\beta dW^F_t \\
        d\sigma_t &= \nu \sigma_t dW^\sigma_t

    with Wiener processes :math:`W^F_t` and :math:`W^\sigma_t` of
    correlation :math:`\rho`. The exponent :math:`\beta` goes from 0, a
    normal model in which the forward can become negative, to 1, a lognormal
    model.

    A realization has two components, the forward and the volatility. The
    volatility is exact. The forward is exact given the volatility for
    :math:`\beta = 0`, uses the Euler method on its logarithm for
    :math:`\beta = 1`, and the Euler method otherwise, where a forward which
    reaches zero stays there.

    :param volvol: the volatility of the volatility, or :math:`\nu` above
    :param beta: the exponent :math:`\beta` in :math:`[0,1]`
    :param correlation: the correlation of the two Wiener processes, or
        :math:`\rho`
    :param initial_volatility: the volatility at time zero, often called
        :math:`\alpha`
    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    components = ("forward", "volatility")

    def __init__(
        self,
        *,
        volvol: float = 0.4,
        beta: float = 0.5,
        correlation: float = -0.3,
        initial_volatility: float = 0.2,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(t=t, rng=rng)

        self.volvol = volvol
        self.beta = beta
        self.correlation = correlation
        self.initial_volatility = initial_volatility

    def __str__(self) -> str:
        return (
            f"SABR model with volvol={self.volvol}, beta={self.beta}, "
            f"correlation={self.correlation} on [0, {self.t}]"
        )

    def __repr__(self) -> str:
        return (
            f"SABRModel(volvol={self.volvol}, beta={self.beta}, correlation={self.correlation}, "
            f"initial_volatility={self.initial_volatility}, t={self.t})"
        )

    @property
    def volvol(self) -> float:
        r"""Volatility of the volatility, or :math:`\nu`."""
        return self.__volvol

    @volvol.setter
    def volvol(self, value: float) -> None:
        check_nonnegative_number(value=value, name="Volatility of the volatility")

        self.__volvol = float(value)

    @property
    def beta(self) -> float:
        r"""Exponent of the forward in its volatility, or :math:`\beta`."""
        return self.__beta

    @beta.setter
    def beta(self, value: float) -> None:
        check_nonnegative_number(value=value, name="Beta")
        if value > 1:
            raise ValueError(f"Beta value must be at most 1; got {value}.")

        self.__beta = float(value)

    @property
    def correlation(self) -> float:
        r"""Correlation of the two Wiener processes, or :math:`\rho`."""
        return self.__correlation

    @correlation.setter
    def correlation(self, value: float) -> None:
        self.__correlation = self._check_correlation(value)

    @property
    def initial_volatility(self) -> float:
        """Volatility at time zero."""
        return self.__initial_volatility

    @initial_volatility.setter
    def initial_volatility(self, value: float) -> None:
        check_positive_number(value=value, name="Initial volatility")

        self.__initial_volatility = float(value)

    @override
    def _useful_workers(self, n: int, paths: int) -> int:
        workers = super()._useful_workers(n, paths)
        if self.beta in (0.0, 1.0):
            # No step is taken in Python, so every thread is useful.
            return workers
        return max(1, min(workers, self._max_stepping_workers, paths // _PATHS_PER_WORKER))

    def _check_initial(self, initial: float) -> float:
        """Check an initial forward and return it as a float."""
        if self.beta != 0:
            check_positive_number(value=initial, name="Initial")
        else:
            check_numeric(value=initial, name="Initial")
        return float(initial)

    def _values(
        self,
        for_volatility: npt.NDArray[np.float64],
        for_forward: npt.NDArray[np.float64],
        delta_t: float | npt.NDArray[np.float64],
        initial: float,
    ) -> npt.NDArray[np.float64]:
        """Compute realizations from the increments of the Wiener processes.

        :param for_volatility: the increments for the volatility
        :param for_forward: the increments for the forward
        :param delta_t: the length of the steps, a number or a column with
            one length per step
        :param initial: the forward at time zero
        :returns: an array of shape ``(paths, 2, n + 1)``
        """
        n, paths = for_forward.shape

        # The volatility is a geometric Brownian motion without drift.
        logarithms = np.zeros((n + 1, paths))
        np.cumsum(
            self.volvol * for_volatility - self.volvol**2 * delta_t / 2.0,
            axis=0,
            out=logarithms[1:],
        )
        volatilities = self.initial_volatility * np.exp(logarithms)
        before = volatilities[:-1]

        if self.beta == 0:
            forwards = initial + np.cumsum(before * for_forward, axis=0)
        elif self.beta == 1:
            forwards = initial * np.exp(
                np.cumsum(before * for_forward - before**2 * delta_t / 2.0, axis=0)
            )
        else:
            forwards = euler_forwards(initial, self.beta, before, for_forward)

        realizations = np.empty((paths, 2, n + 1))
        realizations[:, 0, 0] = initial
        realizations[:, 0, 1:] = forwards.T
        realizations[:, 1, :] = volatilities.T
        return realizations

    def _sample_paths_from(self, n: int, paths: int, initial: float) -> npt.NDArray[np.float64]:
        """Generate several realizations from an initial forward."""
        initial = self._check_initial(initial)
        self._check_paths(n, paths)

        increments = self._wiener_increments(n, paths, self.correlation)
        return self._values(*increments, self.t / n, initial)

    @override
    def _sample_paths(self, n: int, paths: int) -> npt.NDArray[np.float64]:
        return self._sample_paths_from(n, paths, 1.0)

    def sample_with_initial(self, n: int, initial: float = 1.0) -> npt.NDArray[np.float64]:
        """Generate a realization starting from an initial forward.

        :param n: the number of increments to generate
        :param initial: the forward at time zero
        :returns: the realization, with the forward in the first row and the
            volatility in the second
        """
        realization: npt.NDArray[np.float64] = self._sample_paths_from(n, 1, initial)[0]
        return realization

    def sample_paths_with_initial(
        self,
        n: int,
        paths: int,
        initial: float = 1.0,
        workers: int = 1,
    ) -> npt.NDArray[np.float64]:
        """Generate several realizations starting from an initial forward.

        :param n: the number of increments of each realization
        :param paths: the number of realizations
        :param initial: the forward at time zero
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
        """Generate a realization at specified times, from a forward of 1.

        :param times: a vector of increasing time values at which to generate
            the realization
        :returns: the realization, with the forward in the first row and the
            volatility in the second, and one value per time
        """
        return self.sample_at_with_initial(times, 1.0)

    def sample_at_with_initial(
        self,
        times: npt.ArrayLike,
        initial: float = 1.0,
    ) -> npt.NDArray[np.float64]:
        """Generate a realization at specified times from an initial forward.

        The volatility is exact at every time. The forward is as accurate as
        the longest step between two times is short.

        :param times: a vector of increasing time values at which to generate
            the realization
        :param initial: the forward at time zero
        :returns: the realization, with the forward in the first row and the
            volatility in the second, and one value per time
        """
        initial = self._check_initial(initial)
        steps, starts_at_zero = steps_from_zero(times)

        lengths = steps[:, np.newaxis]
        increments = self._wiener_increments(len(steps), 1, self.correlation, lengths)
        realization: npt.NDArray[np.float64] = self._values(*increments, lengths, initial)[0]
        return realization if starts_at_zero else realization[:, 1:]
