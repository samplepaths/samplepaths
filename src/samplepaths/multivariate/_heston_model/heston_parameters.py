"""Parameters of the models with a square-root variance."""

from numpy.random import Generator

from ...utils.validation import check_nonnegative_number, check_numeric, check_positive_number
from ..vector_process import VectorProcess


class HestonParameters(VectorProcess):
    r"""Base class of the Heston model, with its parameters.

    :param drift: the drift of the price, or :math:`\mu`
    :param speed: the speed of reversion of the variance, or :math:`\kappa`
    :param mean: the long-run variance, or :math:`\theta`
    :param vol: the volatility of the variance, or :math:`\xi`
    :param correlation: the correlation of the two Wiener processes, or
        :math:`\rho`
    :param initial_variance: the variance at time zero; the long-run
        variance if not given
    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    def __init__(
        self,
        *,
        drift: float = 0.0,
        speed: float = 1.0,
        mean: float = 0.04,
        vol: float = 0.2,
        correlation: float = -0.5,
        initial_variance: float | None = None,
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

    @property
    def drift(self) -> float:
        r"""Drift of the price, or :math:`\mu`."""
        return self.__drift

    @drift.setter
    def drift(self, value: float) -> None:
        check_numeric(value=value, name="Drift")

        self.__drift = float(value)

    @property
    def speed(self) -> float:
        r"""Speed of reversion of the variance, or :math:`\kappa`."""
        return self.__speed

    @speed.setter
    def speed(self, value: float) -> None:
        check_positive_number(value=value, name="Speed")

        self.__speed = float(value)

    @property
    def mean(self) -> float:
        r"""Long-run variance, or :math:`\theta`."""
        return self.__mean

    @mean.setter
    def mean(self, value: float) -> None:
        check_positive_number(value=value, name="Mean")

        self.__mean = float(value)

    @property
    def vol(self) -> float:
        r"""Volatility of the variance, or :math:`\xi`."""
        return self.__vol

    @vol.setter
    def vol(self, value: float) -> None:
        check_positive_number(value=value, name="Volatility")

        self.__vol = float(value)

    @property
    def correlation(self) -> float:
        r"""Correlation of the two Wiener processes, or :math:`\rho`."""
        return self.__correlation

    @correlation.setter
    def correlation(self, value: float) -> None:
        self.__correlation = self._check_correlation(value)

    @property
    def initial_variance(self) -> float:
        """Variance at time zero."""
        return self.mean if self.__initial_variance is None else self.__initial_variance

    @initial_variance.setter
    def initial_variance(self, value: float | None) -> None:
        if value is not None:
            check_nonnegative_number(value=value, name="Initial variance")
            value = float(value)

        self.__initial_variance = value
