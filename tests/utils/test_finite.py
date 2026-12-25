"""Tests of the rejection of parameters and times which are not finite."""

import math
from typing import Any

import numpy as np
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
        samplepaths.BrownianMotion().sample_at(np.array(times))


@pytest.mark.parametrize("name", ["BrownianBridge", "BrownianExcursion", "BrownianMeander"])
def test_only_time_zero(name: str) -> None:
    assert getattr(samplepaths, name)().sample_at([0.0]).tolist() == [0.0]


@pytest.mark.parametrize("times", [[0.0, 1.0, 1.0], [1.0, 0.5], [-1.0, 0.5]])
def test_variance_gamma_times(times: list[float]) -> None:
    with pytest.raises(ValueError, match="Times must be"):
        samplepaths.VarianceGammaProcess().sample_at(np.array(times))


@pytest.mark.parametrize(
    "name", ["CorrelatedBrownianMotions", "CorrelatedFractionalBrownianMotions"]
)
def test_correlation_is_read_only(name: str) -> None:
    with pytest.raises(ValueError, match="read-only"):
        getattr(samplepaths, name)(correlation=0.5).correlation[0, 1] = 5.0


def test_initial_forward_must_be_a_number() -> None:
    with pytest.raises(TypeError):
        samplepaths.SABRModel(beta=0.0).sample_with_initial(3, "1")  # type: ignore[arg-type]
