"""CGMY process."""

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from .._compat import override
from ..utils.validation import check_positive_number
from ._tempered_stable import tempered_stable
from .levy_process import LevyProcess


class CGMYProcess(LevyProcess):
    r"""CGMY process, a tempered stable process.

    .. image:: /_static/cgmy_process.png
        :scale: 50%

    The process of Carr, Geman, Madan and Yor moves by jumps only. A jump of
    the size :math:`x` has the intensity

    .. math::

        C \frac{e^{-M x}}{x^{1 + Y}} \text{ for } x > 0, \qquad
        C \frac{e^{-G |x|}}{|x|^{1 + Y}} \text{ for } x < 0

    and the process the characteristic function

    .. math::

        E e^{i u X_t} = \exp\left( t C \Gamma(-Y) \left(
        (M - iu)^Y - M^Y + (G + iu)^Y - G^Y \right) \right)

    For :math:`Y < 1` the paths have a finite variation, and for :math:`Y > 1`
    an infinite one, as those of a Brownian motion. In the limit
    :math:`Y \to 0` it is a variance gamma process.

    The process has the mean
    :math:`t C \Gamma(1 - Y) \left(M^{Y - 1} - G^{Y - 1}\right)`. For
    :math:`Y > 1` the small jumps are compensated, so that jumps up lower the
    mean and jumps down raise it.

    The increments are drawn by rejection from stable variates. They are
    exact for :math:`Y < 1`, and for :math:`Y > 1` up to a probability below
    1e-13 for each variate.

    :param intensity: the intensity of the jumps, or :math:`C` above
    :param tempering_down: the rate at which large jumps down get rare, or
        :math:`G` above
    :param tempering_up: the rate at which large jumps up get rare, or
        :math:`M` above
    :param stability: the activity of the small jumps, or :math:`Y` above,
        between 0 and 2 but not 1; sampling slows down near 1 and 2 and
        with a strong tempering
    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    _parallel_paths = True

    def __init__(
        self,
        *,
        intensity: float = 1.0,
        tempering_down: float = 5.0,
        tempering_up: float = 5.0,
        stability: float = 0.5,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(t=t, rng=rng)

        self.intensity = intensity
        self.tempering_down = tempering_down
        self.tempering_up = tempering_up
        self.stability = stability

    def __str__(self) -> str:
        return (
            f"CGMY process with "
            f"intensity={self.intensity}, "
            f"tempering_down={self.tempering_down}, "
            f"tempering_up={self.tempering_up}, "
            f"stability={self.stability} "
            f"on [0, {self.t}]"
        )

    def __repr__(self) -> str:
        return (
            "CGMYProcess("
            f"intensity={self.intensity}, "
            f"tempering_down={self.tempering_down}, "
            f"tempering_up={self.tempering_up}, "
            f"stability={self.stability}, "
            f"t={self.t})"
        )

    @property
    def intensity(self) -> float:
        r"""Intensity of the jumps, or :math:`C`."""
        return self.__intensity

    @intensity.setter
    def intensity(self, value: float) -> None:
        check_positive_number(value=value, name="Intensity")

        self.__intensity = float(value)

    @property
    def tempering_down(self) -> float:
        r"""Tempering of the jumps down, or :math:`G`."""
        return self.__tempering_down

    @tempering_down.setter
    def tempering_down(self, value: float) -> None:
        check_positive_number(value=value, name="Tempering of the jumps down")

        self.__tempering_down = float(value)

    @property
    def tempering_up(self) -> float:
        r"""Tempering of the jumps up, or :math:`M`."""
        return self.__tempering_up

    @tempering_up.setter
    def tempering_up(self, value: float) -> None:
        check_positive_number(value=value, name="Tempering of the jumps up")

        self.__tempering_up = float(value)

    @property
    def stability(self) -> float:
        r"""Activity of the small jumps, or :math:`Y`."""
        return self.__stability

    @stability.setter
    def stability(self, value: float) -> None:
        check_positive_number(value=value, name="Stability")
        if value >= 2 or value == 1:
            raise ValueError(f"Stability must be between 0 and 2, and not 1; got {value}.")

        self.__stability = float(value)

    @override
    def _increments(self, lengths: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        up, down = (
            tempered_stable(
                self.rng,
                lengths,
                intensity=self.intensity,
                tempering=tempering,
                stability=self.stability,
            )
            for tempering in (self.tempering_up, self.tempering_down)
        )
        return up - down
