"""Tests of the bilateral gamma process and the two tempered stable processes."""

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.special import gamma
from scipy.stats import ks_2samp

from samplepaths.continuous import (
    BilateralGammaProcess,
    CGMYProcess,
    TemperedStableSubordinator,
    VarianceGammaProcess,
)

U = np.array([0.5, 2.0, 5.0])


def _characteristic(process: Any, n: int, paths: int = 100_000) -> npt.NDArray[np.complex128]:
    """Estimate the characteristic function of the final value."""
    final = process.sample_paths(n, paths)[:, -1]
    return np.asarray(np.exp(1j * np.outer(final, U)).mean(axis=0))


@pytest.mark.parametrize(
    "process_type, name",
    [
        (BilateralGammaProcess, "shape_up"),
        (BilateralGammaProcess, "rate_up"),
        (BilateralGammaProcess, "shape_down"),
        (BilateralGammaProcess, "rate_down"),
        (CGMYProcess, "intensity"),
        (CGMYProcess, "tempering_down"),
        (CGMYProcess, "tempering_up"),
        (CGMYProcess, "stability"),
        (TemperedStableSubordinator, "intensity"),
        (TemperedStableSubordinator, "tempering"),
        (TemperedStableSubordinator, "stability"),
    ],
)
def test_parameters_are_positive_numbers(process_type: Any, name: str) -> None:
    with pytest.raises(TypeError):
        process_type(**{name: "a"})
    for value in (0, -1.0):
        with pytest.raises(ValueError):
            process_type(**{name: value})

    process = process_type()
    setattr(process, name, 0.25)
    assert f"{name}=0.25" in repr(process)


@pytest.mark.parametrize("stability", [1, 2, 2.5])
def test_invalid_stability(stability: float) -> None:
    with pytest.raises(ValueError):
        CGMYProcess(stability=stability)
    with pytest.raises(ValueError):
        TemperedStableSubordinator(stability=stability)


def test_str_repr() -> None:
    assert str(BilateralGammaProcess(shape_up=2)) == (
        "Bilateral gamma process with shape_up=2.0, rate_up=1.0, shape_down=1.0, rate_down=1.0 "
        "on [0, 1.0]"
    )
    assert repr(CGMYProcess(t=2.0)) == (
        "CGMYProcess(intensity=1.0, tempering_down=5.0, tempering_up=5.0, stability=0.5, t=2.0)"
    )
    assert repr(TemperedStableSubordinator()) == (
        "TemperedStableSubordinator(intensity=1.0, tempering=1.0, stability=0.5, t=1.0)"
    )


@pytest.mark.parametrize(
    "process_type", [BilateralGammaProcess, CGMYProcess, TemperedStableSubordinator]
)
def test_shapes(process_type: Any) -> None:
    process = process_type()

    assert process.sample(7).shape == (8,)
    assert process.sample(7)[0] == 0
    assert process.sample_at([0.0, 0.1, 3.0]).shape == (3,)
    assert process.sample_at([0.1, 3.0]).shape == (2,)
    with pytest.raises(ValueError):
        process.sample_at([0.0, 2.0, 1.0])
    with pytest.raises(ValueError):
        process.sample(0)


@pytest.mark.parametrize("n", [1, 16])
@pytest.mark.parametrize("stability", [0.3, 0.8, 1.2, 1.5, 1.8])
def test_cgmy_characteristic_function(stability: float, n: int) -> None:
    c, down, up = 0.05, 2.0, 4.0
    process = CGMYProcess(
        intensity=c,
        tempering_down=down,
        tempering_up=up,
        stability=stability,
        t=2.0,
        rng=np.random.default_rng(1),
    )

    terms = (up - 1j * U) ** stability - up**stability
    terms = terms + (down + 1j * U) ** stability - down**stability
    expected = np.exp(2.0 * c * gamma(-stability) * terms)
    np.testing.assert_allclose(_characteristic(process, n), expected, atol=0.012)


@pytest.mark.parametrize("n", [1, 16])
@pytest.mark.parametrize("stability", [0.2, 0.5, 0.9])
def test_subordinator_characteristic_function(stability: float, n: int) -> None:
    process = TemperedStableSubordinator(
        intensity=0.5, tempering=2.0, stability=stability, rng=np.random.default_rng(1)
    )

    terms = (2.0 - 1j * U) ** stability - 2.0**stability
    expected = np.exp(0.5 * gamma(-stability) * terms)
    np.testing.assert_allclose(_characteristic(process, n), expected, atol=0.012)
    assert np.all(np.diff(process.sample_paths(16, 100), axis=1) >= 0)


def test_subordinator_of_stability_one_half_is_inverse_gaussian() -> None:
    rng = np.random.default_rng(1)
    process = TemperedStableSubordinator(intensity=0.5, tempering=2.0, stability=0.5, rng=rng)

    # The inverse Gaussian law with the same transform: its shape is
    # 2 pi c^2 and its mean c sqrt(pi / tempering).
    exact = rng.wald(0.5 * np.sqrt(np.pi / 2.0), 2.0 * np.pi * 0.5**2, 50_000)
    assert ks_2samp(process.sample_paths(4, 50_000)[:, -1], exact).pvalue > 1e-3


def test_bilateral_gamma_characteristic_function() -> None:
    process = BilateralGammaProcess(
        shape_up=2.0, rate_up=3.0, shape_down=0.5, rate_down=1.5, rng=np.random.default_rng(1)
    )

    expected = (1 - 1j * U / 3.0) ** -2.0 * (1 + 1j * U / 1.5) ** -0.5
    np.testing.assert_allclose(_characteristic(process, 8), expected, atol=0.012)


def test_bilateral_gamma_with_equal_shapes_is_variance_gamma() -> None:
    rng = np.random.default_rng(1)
    rate = np.sqrt(2.0)
    first = BilateralGammaProcess(rate_up=rate, rate_down=rate, rng=rng)
    second = VarianceGammaProcess(rng=rng)

    ours = first.sample_paths(8, 50_000)[:, -1]
    theirs = second.sample_paths(8, 50_000)[:, -1]
    assert ks_2samp(ours, theirs).pvalue > 1e-3


@pytest.mark.parametrize(
    "process, expected",
    [
        (BilateralGammaProcess, [0.00000000, 0.18256468, 0.29143379, 1.58394347]),
        (CGMYProcess, [0.00000000, 0.03854221, -0.06500676, -0.06906776]),
        (TemperedStableSubordinator, [0.00000000, 0.20557629, 1.83795752, 2.30673212]),
    ],
)
def test_seeded_values(process: Any, expected: list[float]) -> None:
    samples = process(rng=np.random.default_rng(1234567890)).sample(3)

    np.testing.assert_allclose(samples, expected, atol=1e-7)
