"""Gamma process."""

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from samplepaths.utils.validation import (
    check_positive_integer,
    check_positive_number,
    times_to_increments,
)

from .._compat import override
from ..base import BaseTimeProcess


class GammaProcess(BaseTimeProcess):
    """Gamma process.

    .. image:: /_static/gamma_process.png
        :scale: 50%

    A Gamma process (discretely sampled) is the summation of stationary
    independent increments which are distributed as gamma random variables.
    This class supports instantiation using the mean/variance parametrization
    or the rate/scale parametrization. The mean is ``rate / scale`` and the
    variance is ``rate / scale**2``, and changing one parameter updates the
    other parametrization.

    :param mean: mean increase per unit time; supply with
        :py:attr:`variance`
    :param variance: variance of increase per unit time; supply with
        :py:attr:`mean`
    :param rate: the rate of jump arrivals; supply with :py:attr:`scale`
    :param scale: the inverse of the size of the jumps, so that a larger value
        gives smaller jumps; supply with :py:attr:`rate`
    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    _parallel_paths = True

    def __init__(
        self,
        *,
        mean: float | None = None,
        variance: float | None = None,
        rate: float | None = None,
        scale: float | None = None,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(t=t, rng=rng)
        if rate is None and scale is None:
            if mean is None or variance is None:
                raise ValueError(
                    "Invalid parametrization. Must provide either mean and "
                    "variance or rate and scale."
                )
            self._set_mean_and_variance(mean, variance)
        elif mean is None and variance is None:
            if rate is None or scale is None:
                raise ValueError(
                    "Invalid parametrization. Must provide either mean and "
                    "variance or rate and scale."
                )
            self._set_rate_and_scale(rate, scale)
        else:
            raise ValueError(
                "Invalid parametrization. Must provide either mean and variance or rate and scale."
            )

    def __str__(self) -> str:
        return f"Gamma process with rate = {self.rate} and scale = {self.scale} on [0, {self.t}]"

    def __repr__(self) -> str:
        return f"GammaProcess(rate={self.rate}, scale={self.scale}, t={self.t})"

    def _set_mean_and_variance(self, mean: float, variance: float) -> None:
        """Set the mean and the variance, and the rate and the scale from them."""
        check_positive_number(value=mean, name="Mean parameter")
        check_positive_number(value=variance, name="Variance parameter")
        self._store(mean, variance, mean**2.0 / variance, 1.0 * mean / variance)

    def _set_rate_and_scale(self, rate: float, scale: float) -> None:
        """Set the rate and the scale, and the mean and the variance from them."""
        check_positive_number(value=rate, name="Rate parameter")
        check_positive_number(value=scale, name="Scale parameter")
        mean = 1.0 * rate / scale
        self._store(mean, 1.0 * mean / scale, rate, scale)

    def _store(self, mean: float, variance: float, rate: float, scale: float) -> None:
        """Store both parametrizations, unless a derived value underflows to zero."""
        check_positive_number(value=mean, name="Mean parameter")
        check_positive_number(value=variance, name="Variance parameter")
        check_positive_number(value=rate, name="Rate parameter")
        check_positive_number(value=scale, name="Scale parameter")

        self.__mean = float(mean)
        self.__variance = variance
        self.__rate = rate
        self.__scale = scale

    @property
    def mean(self) -> float:
        """Mean increase per unit time.

        Setting it keeps the variance, and updates the rate and the scale.
        """
        return self.__mean

    @mean.setter
    def mean(self, value: float) -> None:
        self._set_mean_and_variance(value, self.variance)

    @property
    def variance(self) -> float:
        """Variance of increase per unit time.

        Setting it keeps the mean, and updates the rate and the scale.
        """
        return self.__variance

    @variance.setter
    def variance(self, value: float) -> None:
        self._set_mean_and_variance(self.mean, value)

    @property
    def rate(self) -> float:
        """Rate of jump arrivals.

        Setting it keeps the scale, and updates the mean and the variance.
        """
        return self.__rate

    @rate.setter
    def rate(self, value: float) -> None:
        self._set_rate_and_scale(value, self.scale)

    @property
    def scale(self) -> float:
        """Inverse of the size of the jumps.

        Setting it keeps the rate, and updates the mean and the variance.
        """
        return self.__scale

    @scale.setter
    def scale(self, value: float) -> None:
        self._set_rate_and_scale(self.rate, value)

    def _sample_gamma_process(self, n: int) -> npt.NDArray[np.float64]:
        """Sample a Gamma process."""
        check_positive_integer(n=n, name="Number of increments")
        self.set_times(n)

        delta_t = 1.0 * self.t / n

        shape = 1.0 * self.mean**2 * delta_t / self.variance
        scale = 1.0 * self.variance / self.mean

        samples = np.cumsum(self.rng.gamma(shape=shape, scale=scale, size=n))
        return np.concatenate(([0], samples))

    def _sample_gamma_process_at(self, times: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Sample a Gamma process at specific times."""
        zero = times[0] == 0
        if not zero:
            times = np.insert(times, 0, [0])
        increments = times_to_increments(times=times)

        scale = self.variance / self.mean
        shape_coef = self.mean**2 / self.variance

        samples = np.cumsum(self.rng.gamma(shape=shape_coef * increments, scale=scale))
        if zero:
            samples = np.concatenate(([0.0], samples))

        return samples

    @override
    def sample(self, n: int) -> npt.NDArray[np.float64]:
        return self._sample_gamma_process(n)

    @override
    def sample_at(self, times: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return self._sample_gamma_process_at(times)

    @override
    def _sample_paths(self, n: int, paths: int) -> npt.NDArray[np.float64]:
        check_positive_integer(n=n, name="Number of increments")
        check_positive_integer(n=paths, name="Number of paths")
        self.set_times(n)

        delta_t = 1.0 * self.t / n

        shape = 1.0 * self.mean**2 * delta_t / self.variance
        scale = 1.0 * self.variance / self.mean

        increments = self.rng.gamma(shape=shape, scale=scale, size=(paths, n))
        return np.concatenate((np.zeros((paths, 1)), np.cumsum(increments, axis=1)), axis=1)
