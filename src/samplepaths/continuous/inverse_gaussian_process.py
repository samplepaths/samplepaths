"""Inverse Gaussian process."""

import inspect
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from .._compat import override
from ..base import BaseTimeProcess
from ..utils.validation import check_increments, check_positive_integer, check_positive_number


class InverseGaussianProcess(BaseTimeProcess):
    r"""Inverse Gaussian process.

    .. image:: /_static/inverse_gaussian.png
        :scale: 50%

    An inverse Gaussian process has independent increments which follow an
    inverse Gaussian distribution with parameters defined by a monotonically
    increasing function, :math:`\Gamma(t)`. E.g. for increment :math:`[s, t]`:

    :math:`\mathcal{IG}(\Gamma(t) - \Gamma(s), \eta(\Gamma(t) - \Gamma(s))^2)`

    Uses a method for generating inverse Gaussian variates from:

    * Michael, John R., William R. Schucany, and Roy W. Haas. "Generating
      random variates using transformations with multiple roots." The
      American Statistician 30, no. 2 (1976): 88-90.

    :param mean: a callable with one argument :math:`\Gamma(t)` such
        that :math:`\Gamma(t') > \Gamma(t) \forall t' > t`. Default is the
        identity function.
    :param scale: scale factor of the shape parameter of the inverse
        gaussian, or :math:`\eta` from the above equation.
    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    _parallel_paths = True

    def __init__(
        self,
        *,
        mean: Callable[[float], float] = lambda x: x,
        scale: float = 1.0,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(t=t, rng=rng)

        self.mean = mean
        self.scale = scale

        self.__ms: npt.NDArray[np.float64] | None = None
        self.__ms_key: tuple[int, float, Callable[[float], float]] | None = None

    def __str__(self) -> str:
        return (
            f"Inverse Gaussian process with mean {self._mean_name()} "
            f"and scale {self.scale} on interval [0, {self.t}]."
        )

    def __repr__(self) -> str:
        return f"InverseGaussianProcess(mean={self._mean_name()}, scale={self.scale}, t={self.t})"

    def _mean_name(self) -> str:
        """Return the name of the mean function, or its representation without one."""
        return str(getattr(self.mean, "__name__", repr(self.mean)))

    @property
    def mean(self) -> Callable[[float], float]:
        """Mean function."""
        return self.__mean

    @mean.setter
    def mean(self, value: Callable[[float], float]) -> None:
        if not callable(value):
            raise TypeError(f"Mean must be a callable function; got {type(value)}.")

        try:
            num_args = len(inspect.signature(value).parameters)
        except Exception as e:
            raise TypeError("Mean must be an inspectable callable.") from e

        if num_args != 1:
            raise ValueError("Mean must be a function of one argument.")

        self.__mean = value

    @property
    def scale(self) -> float:
        """Scale parameter."""
        return self.__scale

    @scale.setter
    def scale(self, value: float) -> None:
        check_positive_number(value=value, name="Scale")

        self.__scale = value

    def _check_mean(self, left: float, right: float) -> float:
        """Check the validity of the mean function."""
        delta = self.mean(right) - self.mean(left)

        if delta <= 0:
            raise ValueError("Mean must be monotonically increasing.")

        return delta

    def _update_mean_increments(self, n: int) -> None:
        """Compute the increments of the mean function for n increments."""
        self.set_times(n)

        key = (n, self.t, self.mean)
        cached = self.__ms_key
        if cached is None or cached[:2] != key[:2] or cached[2] is not key[2]:
            self.__ms_key = key
            self.__ms = np.zeros(n)
            for k in range(n):
                self.__ms[k] = self._check_mean(
                    self.times[k],
                    self.times[k + 1],
                )

    def _increments(
        self,
        ms: npt.NDArray[np.float64],
        shape: tuple[int, ...],
    ) -> npt.NDArray[np.float64]:
        """Draw inverse Gaussian increments with the given means."""
        ys = self.rng.normal(size=shape) ** 2

        # The smaller root of Michael, Schucany and Haas. The difference in
        # their formula loses all its digits when the shape is small compared
        # with the mean; dividing by the larger root gives the same value and
        # is always positive.
        ratios = ys / (self.scale * ms)
        xs = ms / (1 + ratios / 2 + np.sqrt(ratios * (4 + ratios)) / 2)

        zs = self.rng.uniform(size=shape)

        increments: npt.NDArray[np.float64] = np.where(zs <= ms / (ms + xs), xs, ms**2 / xs)
        return increments

    def _sample_inverse_gaussian_process(
        self,
        n: int,
    ) -> npt.NDArray[np.float64]:
        """Generate a realization of the inverse Gaussian process.

        Generate an inverse Gaussian process realization with n increments.
        """
        self._update_mean_increments(n)
        assert self.__ms is not None

        return np.concatenate(([0.0], np.cumsum(self._increments(self.__ms, (n,)))))

    @override
    def sample(self, n: int) -> npt.NDArray[np.float64]:
        return self._sample_inverse_gaussian_process(n)

    def _sample_inverse_gaussian_process_at(
        self,
        times: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Generate an inverse Gaussian process at specified times."""
        times = np.asarray(times, dtype=np.float64)
        zero = times[0] == 0
        if not zero:
            times = np.insert(times, 0, 0.0)
        check_increments(times=times)

        n = len(times) - 1
        ms = np.zeros(n)
        for k in range(n):
            ms[k] = self._check_mean(times[k], times[k + 1])

        samples = np.cumsum(self._increments(ms, (n,)))
        if zero:
            samples = np.insert(samples, 0, 0.0)

        return samples

    @override
    def sample_at(
        self,
        times: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        return self._sample_inverse_gaussian_process_at(times)

    @override
    def _sample_paths(self, n: int, paths: int) -> npt.NDArray[np.float64]:
        check_positive_integer(n=paths, name="Number of paths")
        self._update_mean_increments(n)
        assert self.__ms is not None

        increments = self._increments(self.__ms, (paths, n))
        return np.concatenate((np.zeros((paths, 1)), np.cumsum(increments, axis=1)), axis=1)

    @override
    def _prepare_paths(self, n: int) -> None:
        self._update_mean_increments(n)
