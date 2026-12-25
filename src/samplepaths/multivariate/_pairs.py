"""Parameters which take one value for each of two factors."""

from collections.abc import Sequence

from ..utils.validation import check_coefficients

Pair = float | Sequence[float]


def two_values(value: object, name: str) -> tuple[float, float]:
    """Check one number for each factor, or one for both.

    :param value: the value to check
    :param name: the name of the parameter, for the messages of the errors
    :returns: the values of the two factors
    :raises ValueError: if there are more than two values
    """
    values = check_coefficients(value=value, name=name)
    if len(values) == 1:
        values = values * 2
    if len(values) != 2:
        raise ValueError(f"{name} must hold one value for each of the two factors; got {values}.")
    return values[0], values[1]


def check_pair(value: object, name: str, *, positive: bool) -> tuple[float, float]:
    """Check one value which is not negative for each factor, or one for both.

    :param value: the value to check
    :param name: the name of the parameter, for the messages of the errors
    :param positive: whether zero is refused too
    :returns: the values of the two factors
    :raises ValueError: if a value is out of range or there are more than two
    """
    values = two_values(value, name)
    if min(values) < 0 or (positive and min(values) == 0):
        kind = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} values must be {kind}; got {values}.")
    return values
