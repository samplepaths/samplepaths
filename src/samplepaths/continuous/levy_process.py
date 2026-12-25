"""Base class of processes with independent and stationary increments."""

from abc import abstractmethod

import numpy as np
import numpy.typing as npt

from .._compat import override
from ..base import BaseTimeProcess
from ..utils.validation import check_positive_integer, times_to_increments


class LevyProcess(BaseTimeProcess):
    """Lévy process which starts at zero.

    A subclass draws the increments from their exact distribution over
    intervals of any length, and gets every way of sampling from it.
    """

    @abstractmethod
    def _increments(self, lengths: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Draw the increments over intervals of the given lengths.

        :param lengths: the length of each interval
        :returns: independent increments, in an array of the same shape
        """

    @override
    def sample(self, n: int) -> npt.NDArray[np.float64]:
        check_positive_integer(n=n, name="Number of increments")
        self.set_times(n)

        return np.concatenate(([0.0], np.cumsum(self._increments(np.full(n, self.t / n)))))

    @override
    def sample_at(self, times: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        times = np.asarray(times, dtype=np.float64)
        zero = times[0] == 0
        if not zero:
            times = np.insert(times, 0, 0.0)

        samples = np.cumsum(self._increments(times_to_increments(times=times)))
        return np.insert(samples, 0, 0.0) if zero else samples

    @override
    def _sample_paths(self, n: int, paths: int) -> npt.NDArray[np.float64]:
        check_positive_integer(n=n, name="Number of increments")
        self.set_times(n)

        increments = self._increments(np.full((paths, n), self.t / n))
        return np.concatenate((np.zeros((paths, 1)), np.cumsum(increments, axis=1)), axis=1)
