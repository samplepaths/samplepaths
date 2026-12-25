"""Tests of the rejection of parameters and times which are not finite."""

import math
from typing import Any

import pytest

import samplepaths

CASES: list[tuple[str, str]] = [
    ("ARIMAProcess", "ar"),
    ("ARIMAProcess", "scale"),
    ("BernoulliProcess", "p"),
    ("BrownianMotion", "drift"),
    ("BrownianMotion", "t"),
    ("ChineseRestaurantProcess", "discount"),
    ("ChineseRestaurantProcess", "strength"),
    ("CoxIngersollRossProcess", "speed"),
    ("DirichletProcess", "alpha"),
    ("EGARCHProcess", "beta"),
    ("EGARCHProcess", "omega"),
    ("GARCHProcess", "omega"),
    ("HestonModel", "vol"),
]


@pytest.mark.parametrize("value", [math.nan, math.inf])
@pytest.mark.parametrize(("name", "parameter"), CASES)
def test_parameter_must_be_finite(name: str, parameter: str, value: float) -> None:
    arguments: dict[str, Any] = {parameter: value}
    with pytest.raises(ValueError):
        getattr(samplepaths, name)(**arguments)


def test_coefficients_must_be_finite() -> None:
    with pytest.raises(ValueError, match="finite"):
        samplepaths.ARIMAProcess(ar=[0.1, math.nan])


@pytest.mark.parametrize("times", [[0.0, math.nan], [0.0, 1.0, math.inf]])
def test_times_must_be_finite(times: list[float]) -> None:
    with pytest.raises(ValueError, match="finite"):
        samplepaths.BrownianMotion().sample_at(times)
