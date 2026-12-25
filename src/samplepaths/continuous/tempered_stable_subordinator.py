"""Tempered stable subordinator."""

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from .._compat import override
from ..utils.validation import check_positive_number
from ._tempered_stable import tempered_stable
from .levy_process import LevyProcess


class TemperedStableSubordinator(LevyProcess):
    r"""Tempered stable subordinator.

    .. image:: /_static/tempered_stable_subordinator.png
        :scale: 50%

    An increasing process which moves by jumps only. A jump of the size
    :math:`x > 0` has the intensity
    :math:`c e^{-\lambda x} x^{-1-\alpha}`, so the process has the Laplace
    transform

    .. math::

        E e^{-s X_t} = \exp\left( t c \Gamma(-\alpha) \left(
        (s + \lambda)^\alpha - \lambda^\alpha \right) \right)

    It serves as a random clock for other processes. For
    :math:`\alpha = 1/2` it is an inverse Gaussian process, and in the limit
    :math:`\alpha \to 0` a gamma process. The increments are exact.

    :param intensity: the intensity of the jumps, or :math:`c` above
    :param tempering: the rate at which large jumps get rare, or
        :math:`\lambda` above
    :param stability: the activity of the small jumps, or :math:`\alpha`
        above, between 0 and 1
    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    _parallel_paths = True

    def __init__(
        self,
        *,
        intensity: float = 1.0,
        tempering: float = 1.0,
        stability: float = 0.5,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(t=t, rng=rng)

        self.intensity = intensity
        self.tempering = tempering
        self.stability = stability

    def __str__(self) -> str:
        return (
            f"Tempered stable subordinator with "
            f"intensity={self.intensity}, "
            f"tempering={self.tempering}, "
            f"stability={self.stability} "
            f"on [0, {self.t}]"
        )

    def __repr__(self) -> str:
        return (
            "TemperedStableSubordinator("
            f"intensity={self.intensity}, "
            f"tempering={self.tempering}, "
            f"stability={self.stability}, "
            f"t={self.t})"
        )

    @property
    def intensity(self) -> float:
        r"""Intensity of the jumps, or :math:`c`."""
        return self.__intensity

    @intensity.setter
    def intensity(self, value: float) -> None:
        check_positive_number(value=value, name="Intensity")

        self.__intensity = float(value)

    @property
    def tempering(self) -> float:
        r"""Tempering of the jumps, or :math:`\lambda`."""
        return self.__tempering

    @tempering.setter
    def tempering(self, value: float) -> None:
        check_positive_number(value=value, name="Tempering")

        self.__tempering = float(value)

    @property
    def stability(self) -> float:
        r"""Activity of the small jumps, or :math:`\alpha`."""
        return self.__stability

    @stability.setter
    def stability(self, value: float) -> None:
        check_positive_number(value=value, name="Stability")
        if value >= 1:
            raise ValueError(f"Stability must be between 0 and 1; got {value}.")

        self.__stability = float(value)

    @override
    def _increments(self, lengths: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return tempered_stable(
            self.rng,
            lengths,
            intensity=self.intensity,
            tempering=self.tempering,
            stability=self.stability,
        )
