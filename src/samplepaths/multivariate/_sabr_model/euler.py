"""Euler method for the forward of the SABR model."""

import numpy as np
import numpy.typing as npt

#: Number of realizations from which the forwards of all realizations advance
#: together at each step, instead of one realization after the other.
_VECTORIZE_FROM_PATHS = 32


def euler_forwards(
    initial: float,
    beta: float,
    volatilities: npt.NDArray[np.float64],
    increments: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Apply the Euler method to the forward, for an exponent in (0, 1).

    :param initial: the forward at time zero
    :param beta: the exponent of the forward
    :param volatilities: the volatility at the start of each step
    :param increments: the increments of the Wiener process of the forward
    :returns: the forwards after each step, in an array of the shape of
        the increments, ``(n, paths)``
    """
    forwards = np.empty_like(increments)

    if increments.shape[1] < _VECTORIZE_FROM_PATHS:
        # Few realizations: numbers are faster than short arrays.
        columns = zip(volatilities.T.tolist(), increments.T.tolist(), strict=True)
        for column, (sigmas, changes) in enumerate(columns):
            forward = initial
            values = []
            for sigma, change in zip(sigmas, changes, strict=True):
                forward = max(forward + sigma * forward**beta * change, 0.0)
                values.append(forward)
            forwards[:, column] = values
        return forwards

    current = np.full(increments.shape[1], initial)
    for step, (sigma, change) in enumerate(zip(volatilities, increments, strict=True)):
        current = np.maximum(current + sigma * current**beta * change, 0.0)
        forwards[step] = current
    return forwards
