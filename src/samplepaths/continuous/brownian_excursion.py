"""Brownian excursion."""

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from .._compat import override
from .brownian_bridge import BrownianBridge


class BrownianExcursion(BrownianBridge):
    """Brownian excursion.

    .. image:: /_static/brownian_excursion.png
        :scale: 50%

    A Brownian excursion is a Brownian bridge from (0, 0) to (t, 0) which is
    conditioned to be nonnegative on the interval [0, t].

    ``sample()`` and ``sample_paths()`` rotate a Brownian bridge to start at
    its minimum. The minimum is taken over the generated points, so the values
    are too low by an amount which vanishes as the number of increments grows.
    ``sample_at()`` is exact at any times: it generates the norm of a
    three-dimensional Brownian bridge, which ends at the last time given.

    The rotation is from

    * Biane, Philippe. "Relations entre pont et excursion du mouvement
      Brownien reel." Ann. Inst. Henri Poincare 22, no. 1 (1986): 1-7.

    * Vervaat, Wim. "A relation between Brownian bridge and Brownian
      excursion." The Annals of Probability (1979): 143-149.

    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    _even_in_normals = True

    def __init__(
        self,
        *,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(
            b=0.0,
            t=t,
            rng=rng,
        )

    def __str__(self) -> str:
        return f"Brownian excursion on [0, {self.t}]"

    def __repr__(self) -> str:
        return f"BrownianExcursion(t={self.t})"

    def _sample_brownian_excursion(self, n: int) -> npt.NDArray[np.float64]:
        """Generate a Brownian excursion."""
        brownian_bridge = self._sample_brownian_bridge(n)
        idx_min = np.argmin(brownian_bridge)
        indices = (idx_min + np.arange(n + 1)) % n
        s: npt.NDArray[np.float64] = brownian_bridge[indices] - brownian_bridge[idx_min]
        return s

    def _sample_brownian_excursion_at(
        self,
        times: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Generate a Brownian excursion at specified times.

        The rotation of a bridge needs equal steps and many of them. The norm
        of three independent bridges has the distribution of the excursion at
        any times.
        """
        times = np.asarray(times, dtype=np.float64)

        bridge_1 = self._sample_brownian_bridge_at(times)
        bridge_2 = self._sample_brownian_bridge_at(times)
        bridge_3 = self._sample_brownian_bridge_at(times)

        s: npt.NDArray[np.float64] = np.sqrt(bridge_1**2 + bridge_2**2 + bridge_3**2)
        # The bridges end at zero up to rounding.
        s[-1] = 0.0
        return s

    @override
    def sample(self, n: int) -> npt.NDArray[np.float64]:
        return self._sample_brownian_excursion(n)

    @override
    def sample_at(
        self,
        times: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        return self._sample_brownian_excursion_at(times)

    @override
    def _sample_paths(self, n: int, paths: int) -> npt.NDArray[np.float64]:
        bridges = self._sample_brownian_bridge_paths(n, paths)

        # Rotate every bridge to start at its minimum.
        idx_min = np.argmin(bridges, axis=1)
        indices = (idx_min[:, np.newaxis] + np.arange(n + 1)) % n
        minimums = bridges[np.arange(paths), idx_min][:, np.newaxis]

        excursions: npt.NDArray[np.float64] = (
            np.take_along_axis(bridges, indices, axis=1) - minimums
        )
        return excursions
