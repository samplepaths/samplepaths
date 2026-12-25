"""Random walk."""

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from .._compat import override
from ..base import BaseSequenceProcess
from ..utils.validation import (
    check_nonnegative_number,
    check_numeric,
    check_positive_integer,
)


class RandomWalk(BaseSequenceProcess):
    """Random walk.

    .. image:: /_static/random_walk.png
        :scale: 50%

    A random walk is a sequence of random steps taken from a set of step sizes
    with a probability distribution. By default this object defines the steps
    to be [-1, 1] with probability 1/2 for each possibility.

    :param steps: a vector of possible deltas to apply at each step.
    :param weights: a corresponding vector of weights associated with each
        step value. If not provided each step has equal weight/probability.
    """

    _parallel_paths = True

    def __init__(
        self,
        *,
        steps: list[float | int] | npt.NDArray[np.float64] | None = None,
        weights: list[float | int] | npt.NDArray[np.float64] | None = None,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(rng=rng)
        self.steps = [-1.0, 1.0] if steps is None else steps
        self.weights = [1.0 for _ in self.steps] if weights is None else weights
        self._check_lengths()

    def __str__(self) -> str:
        return f"Random walk steps = {self.steps} and weights = {self.weights}"

    def __repr__(self) -> str:
        return f"RandomWalk(steps={self.steps}, weights={self.weights})"

    def _check_lengths(self) -> None:
        """Ensure that there is one weight per step.

        The steps and the weights are set one after the other, so this is
        checked when both are used, and not when one of them is set.
        """
        if len(self.steps) != len(self.p):
            raise ValueError(
                "Steps and weights must have the same length; "
                f"got {len(self.steps)} steps and {len(self.p)} weights."
            )

    @property
    def p(self) -> npt.NDArray[np.float64]:
        """Step probabilities, normalized from :py:attr:`weights`.

        Setting them sets the weights to the same values.
        """
        return self.__p

    @p.setter
    def p(self, values: list[float] | npt.NDArray[np.float64]) -> None:
        self.__p = np.array(values, dtype=np.float64, copy=True)
        self.__weights = self.__p.copy()

    @property
    def steps(self) -> npt.NDArray[np.float64]:
        """Possible steps.

        After setting another number of steps, set as many weights.
        """
        return self.__steps

    @steps.setter
    def steps(self, values: list[float | int] | npt.NDArray[np.float64]) -> None:
        for i, value in enumerate(values):
            check_numeric(value=value, name=f"Step values[{i}] = {value}")

        if len(values) < 1:
            raise ValueError("Steps must have at least one element.")

        self.__steps = np.array(values, dtype=np.float64, copy=True)

    @property
    def weights(self) -> npt.NDArray[np.float64]:
        """Step weights provided.

        Setting them updates the step probabilities.
        """
        return self.__weights

    @weights.setter
    def weights(self, values: list[float | int] | npt.NDArray[np.float64]) -> None:
        for i, value in enumerate(values):
            check_nonnegative_number(value=value, name=f"Weight values[{i}] = {value}")

        total = sum(values)
        if total <= 0:
            raise ValueError("At least one of the weights must be positive.")

        self.p = [1.0 * value / total for value in values]
        self.__weights = np.array(values, dtype=np.float64, copy=True)

    def _sample_random_walk(self, n: int) -> npt.NDArray[np.float64]:
        """Generate a random walk."""
        increments = self._sample_random_walk_increments(n)
        return np.concatenate((np.zeros(1, dtype=increments.dtype), np.cumsum(increments)))

    @override
    def sample(self, n: int) -> npt.NDArray[np.float64]:
        return self._sample_random_walk(n)

    def _sample_random_walk_increments(self, n: int) -> npt.NDArray[np.float64]:
        """Generate a sample of random walk increments."""
        check_positive_integer(n=n)
        self._check_lengths()
        return self.rng.choice(self.steps, p=self.p, size=n)

    def sample_increments(self, n: int) -> npt.NDArray[np.float64]:
        """Generate the increments of a realization.

        :param n: the number of increments to generate
        :returns: the increments
        """
        return self._sample_random_walk_increments(n)

    @override
    def _sample_paths(self, n: int, paths: int) -> npt.NDArray[np.float64]:
        check_positive_integer(n=n)
        check_positive_integer(n=paths, name="Number of paths")
        self._check_lengths()

        increments = self.rng.choice(self.steps, p=self.p, size=(paths, n))
        return np.concatenate(
            (np.zeros((paths, 1), dtype=increments.dtype), np.cumsum(increments, axis=1)),
            axis=1,
        )
