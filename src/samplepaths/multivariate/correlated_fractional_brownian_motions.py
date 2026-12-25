"""Correlated fractional Brownian motions."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from .._compat import override
from .._times import steps_from_zero
from ..noise._driver import follow
from ..noise.fractional_gaussian_noise import FractionalGaussianNoise
from .vector_process import VectorProcess


class CorrelatedFractionalBrownianMotions(VectorProcess):
    r"""Correlated fractional Brownian motions.

    .. image:: /_static/correlated_fractional_brownian_motions.png
        :scale: 50%

    Several fractional Brownian motions :math:`B^1_t, \dots, B^k_t` with the
    same Hurst parameter :math:`H` and a constant correlation:

    .. math::

        \operatorname{cov}(B^i_s, B^j_t)
        = \frac{\rho_{ij}}{2} \left(s^{2H} + t^{2H} - |t - s|^{2H}\right)

    Each of them alone is a
    :py:class:`~samplepaths.continuous.FractionalBrownianMotion`. When
    :math:`H = 1/2`, they are
    :py:class:`~samplepaths.multivariate.CorrelatedBrownianMotions`. The
    realizations are exact: their distribution does not depend on the number
    of steps.

    This is a multivariate fractional Brownian motion with equal Hurst
    parameters whose distribution is the same when time is reversed:

    * Lavancier, Frederic, Anne Philippe, and Donatas Surgailis. "Covariance
      function of vector self-similar processes." Statistics & Probability
      Letters 79, no. 23 (2009): 2415-2421.

    :param hurst: the Hurst parameter of all motions on the interval (0, 1)
    :param correlation: a number between -1 and 1 for two motions, or the
        correlation matrix :math:`\rho` of any number of motions: symmetric,
        with ones on the diagonal and no negative eigenvalue
    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    def __init__(
        self,
        *,
        hurst: float = 0.5,
        correlation: float | Sequence[Sequence[float]] | npt.NDArray[np.float64] = 0.5,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(t=t, rng=rng)

        self.__noise = FractionalGaussianNoise(hurst=hurst, t=self.t, rng=self.rng)
        self.correlation = correlation

    def __str__(self) -> str:
        return (
            f"{len(self.components)} correlated fractional Brownian motions"
            f" with Hurst {self.hurst} on [0, {self.t}]"
        )

    def __repr__(self) -> str:
        return (
            f"CorrelatedFractionalBrownianMotions(hurst={self.hurst},"
            f" correlation={self.correlation.tolist()}, t={self.t})"
        )

    @property
    def hurst(self) -> float:
        """Hurst parameter of all motions."""
        return self.__noise.hurst

    @hurst.setter
    def hurst(self, value: float) -> None:
        self.__noise.hurst = value

    @property
    def correlation(self) -> npt.NDArray[np.float64]:
        r"""Correlation matrix of the motions, or :math:`\rho`."""
        return self.__correlation

    @correlation.setter
    def correlation(
        self, value: float | Sequence[Sequence[float]] | npt.NDArray[np.float64]
    ) -> None:
        self.__correlation, self.__factor = self._factor_correlation(value)
        self.components = tuple(f"motion {index + 1}" for index in range(len(self.__correlation)))

    @override
    def _sample_paths(self, n: int, paths: int) -> npt.NDArray[np.float64]:
        self._check_paths(n, paths)

        self.__noise = follow(self.__noise, self)
        count = len(self.components)
        noise = self.__noise.sample_paths(n, paths * count).reshape(paths, count, n)
        realizations = np.zeros((paths, count, n + 1))
        np.cumsum(self.__factor @ noise, axis=-1, out=realizations[..., 1:])
        return realizations

    @override
    def sample_at(self, times: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Generate a realization at specified times.

        The values are drawn from their joint distribution. The time and the
        memory this takes grow with the cube and the square of the number of
        times.

        :param times: a vector of increasing time values at which to generate
            the realization
        :returns: the realization, with one motion per row and one value per
            time
        """
        steps, starts_at_zero = steps_from_zero(times)

        noise = self.rng.normal(size=(len(self.components), len(steps)))
        increments = self.__factor @ noise @ self._increments_root(steps)
        realization = np.zeros((len(self.components), len(steps) + 1))
        np.cumsum(increments, axis=-1, out=realization[:, 1:])
        return realization if starts_at_zero else realization[:, 1:]

    def _increments_root(self, steps: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return a matrix which turns white noise into the increments of a motion.

        :param steps: the lengths of the steps
        :returns: a matrix whose transpose times itself is the covariance
            matrix of the increments
        """
        ends = np.cumsum(steps)
        starts = np.concatenate(([0.0], ends[:-1]))
        power = 2 * self.hurst

        across = np.abs(np.subtract.outer(ends, starts)) ** power
        covariance = across + across.T
        covariance -= np.abs(np.subtract.outer(starts, starts)) ** power
        covariance -= np.abs(np.subtract.outer(ends, ends)) ** power

        # Scaled to increments of variance one, the matrix keeps its precision
        # when short and long steps are mixed. The symmetric square root also
        # exists when rounding makes it singular, for a Hurst parameter near 1.
        deviations = steps**self.hurst
        correlation = covariance / 2 / np.outer(deviations, deviations)
        eigenvalues, vectors = np.linalg.eigh(correlation)
        root = (vectors * np.sqrt(np.maximum(eigenvalues, 0.0))) @ vectors.T
        scaled: npt.NDArray[np.float64] = root * deviations
        return scaled
