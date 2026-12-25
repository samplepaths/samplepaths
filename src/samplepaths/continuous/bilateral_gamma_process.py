"""Bilateral gamma process."""

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from .._compat import override
from ..utils.validation import check_positive_number
from .levy_process import LevyProcess


class BilateralGammaProcess(LevyProcess):
    r"""Bilateral gamma process.

    .. image:: /_static/bilateral_gamma_process.png
        :scale: 50%

    The difference of two independent gamma processes, one for the jumps up
    and one for the jumps down,

    .. math::

        X_t = \Gamma^+_t - \Gamma^-_t

    where the values at time :math:`t` have the gamma distributions with the
    shapes :math:`\alpha^+ t` and :math:`\alpha^- t` and the rates
    :math:`\lambda^+` and :math:`\lambda^-`. With equal shapes it is a
    variance gamma process.

    :param shape_up: the intensity of the jumps up, or :math:`\alpha^+` above
    :param rate_up: the rate at which large jumps up get rare, or
        :math:`\lambda^+` above
    :param shape_down: the intensity of the jumps down, or :math:`\alpha^-`
        above
    :param rate_down: the rate at which large jumps down get rare, or
        :math:`\lambda^-` above
    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    _parallel_paths = True

    def __init__(
        self,
        *,
        shape_up: float = 1.0,
        rate_up: float = 1.0,
        shape_down: float = 1.0,
        rate_down: float = 1.0,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(t=t, rng=rng)

        self.shape_up = shape_up
        self.rate_up = rate_up
        self.shape_down = shape_down
        self.rate_down = rate_down

    def __str__(self) -> str:
        return (
            f"Bilateral gamma process with "
            f"shape_up={self.shape_up}, "
            f"rate_up={self.rate_up}, "
            f"shape_down={self.shape_down}, "
            f"rate_down={self.rate_down} "
            f"on [0, {self.t}]"
        )

    def __repr__(self) -> str:
        return (
            "BilateralGammaProcess("
            f"shape_up={self.shape_up}, "
            f"rate_up={self.rate_up}, "
            f"shape_down={self.shape_down}, "
            f"rate_down={self.rate_down}, "
            f"t={self.t})"
        )

    @property
    def shape_up(self) -> float:
        r"""Intensity of the jumps up, or :math:`\alpha^+`."""
        return self.__shape_up

    @shape_up.setter
    def shape_up(self, value: float) -> None:
        check_positive_number(value=value, name="Shape of the jumps up")

        self.__shape_up = float(value)

    @property
    def rate_up(self) -> float:
        r"""Rate of the jumps up, or :math:`\lambda^+`."""
        return self.__rate_up

    @rate_up.setter
    def rate_up(self, value: float) -> None:
        check_positive_number(value=value, name="Rate of the jumps up")

        self.__rate_up = float(value)

    @property
    def shape_down(self) -> float:
        r"""Intensity of the jumps down, or :math:`\alpha^-`."""
        return self.__shape_down

    @shape_down.setter
    def shape_down(self, value: float) -> None:
        check_positive_number(value=value, name="Shape of the jumps down")

        self.__shape_down = float(value)

    @property
    def rate_down(self) -> float:
        r"""Rate of the jumps down, or :math:`\lambda^-`."""
        return self.__rate_down

    @rate_down.setter
    def rate_down(self, value: float) -> None:
        check_positive_number(value=value, name="Rate of the jumps down")

        self.__rate_down = float(value)

    @override
    def _increments(self, lengths: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        up = self.rng.standard_gamma(self.shape_up * lengths) / self.rate_up
        down = self.rng.standard_gamma(self.shape_down * lengths) / self.rate_down

        return np.asarray(up - down)
