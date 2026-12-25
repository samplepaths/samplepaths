from collections.abc import Callable
from functools import partial
from operator import mul
from typing import Any

import numpy as np
import pytest

from samplepaths.continuous import InverseGaussianProcess as ProcessType


@pytest.mark.parametrize(
    "mean_func, error_type",
    [
        (
            "invalid",
            TypeError,
        ),
        (
            1,
            TypeError,
        ),
        (
            lambda x, y: x + y,
            ValueError,
        ),
        (
            lambda: 42,
            ValueError,
        ),
    ],
)
def test_inverse_gaussian_process_invalid_mean_func(
    mean_func: Any,
    error_type: type,
) -> None:
    with pytest.raises(error_type):
        ProcessType(mean=mean_func)


@pytest.mark.parametrize(
    "scale, error_type",
    [
        (
            -1,
            ValueError,
        ),
        (
            0,
            ValueError,
        ),
        (
            "invalid",
            TypeError,
        ),
    ],
)
def test_inverse_gaussian_process_invalid_scale(scale: Any, error_type: type) -> None:
    with pytest.raises(error_type):
        ProcessType(scale=scale)


def test_inverse_gaussian_process_str_repr() -> None:
    instance = ProcessType(mean=lambda x: 2 * x, scale=1.5, t=1.0)

    assert (
        str(instance) == "Inverse Gaussian process with mean <lambda> "
        "and scale 1.5 on interval [0, 1.0]."
    )

    assert repr(instance) == "InverseGaussianProcess(mean=<lambda>, scale=1.5, t=1.0)"


def test_inverse_gaussian_process_str_repr_without_a_name() -> None:
    mean = partial(mul, 2.0)
    instance = ProcessType(mean=mean, scale=1.5)

    assert repr(instance) == f"InverseGaussianProcess(mean={mean!r}, scale=1.5, t=1.0)"
    assert repr(mean) in str(instance)


def test_inverse_gaussian_process_sample_shape() -> None:
    instance = ProcessType(mean=lambda x: 2 * x, scale=1.5, t=1.0)
    n = 1000
    samples = instance.sample(n)

    assert samples.shape == (n + 1,)

    t = np.linspace(0, 1.0, n + 1)
    samples_at = instance.sample_at(times=t)

    assert samples_at.shape == (n + 1,)


@pytest.mark.parametrize(
    "mean_func, scale, t, n, expected",
    [
        (
            lambda x: 2 * x,
            1.5,
            2.0,
            5,
            [
                0.0,
                0.151625,
                0.965065,
                1.379829,
                1.768105,
                2.235699,
            ],
        ),
        (
            lambda x: 3 * x,
            2.0,
            1.0,
            5,
            [
                0.0,
                0.113719,
                0.723798,
                1.034872,
                1.326079,
                1.676775,
            ],
        ),
    ],
)
def test_inverse_gaussian_process_sample_values(
    mean_func: Callable[[float], float],
    scale: float,
    t: float,
    n: int,
    expected: list[float],
) -> None:
    rng = np.random.default_rng(1234567890)

    instance = ProcessType(
        mean=mean_func,
        scale=scale,
        t=t,
        rng=rng,
    )

    samples = instance.sample(n)
    np.testing.assert_allclose(samples, expected, rtol=1e-5)


@pytest.mark.parametrize(
    "mean_func, scale, t, n, expected",
    [
        (
            lambda x: 2 * x,
            1.5,
            2.0,
            5,
            [
                0.0,
                0.151625,
                0.965065,
                1.379829,
                1.768105,
                2.235699,
            ],
        ),
        (
            lambda x: 3 * x,
            2.0,
            1.0,
            5,
            [
                0.0,
                0.113719,
                0.723798,
                1.034872,
                1.326079,
                1.676775,
            ],
        ),
    ],
)
def test_inverse_gaussian_process_sample_at_values(
    mean_func: Callable[[float], float],
    scale: float,
    t: float,
    n: int,
    expected: list[float],
) -> None:
    rng = np.random.default_rng(1234567890)

    instance = ProcessType(
        mean=mean_func,
        scale=scale,
        t=t,
        rng=rng,
    )

    times = np.linspace(0, t, n + 1)
    samples_at = instance.sample_at(times)
    np.testing.assert_allclose(samples_at, expected, rtol=1e-5)


def _check_moments(values: np.ndarray, mean: float, scale: float) -> None:
    """Compare with the mean, variance and skewness of an inverse Gaussian."""
    deviations = values - values.mean()
    np.testing.assert_allclose(values.mean(), mean, rtol=0.02)
    np.testing.assert_allclose(values.var(), mean / scale, rtol=0.05)
    np.testing.assert_allclose(
        (deviations**3).mean() / values.std() ** 3, 3 / np.sqrt(scale * mean), rtol=0.1
    )


@pytest.mark.parametrize("n", [1, 16])
def test_inverse_gaussian_process_moments(n: int) -> None:
    instance = ProcessType(
        mean=lambda x: 2 * x + x * x, scale=1.5, t=2.0, rng=np.random.default_rng(1)
    )
    paths = instance.sample_paths(n, 200_000)

    assert np.all(np.diff(paths, axis=1) > 0)
    _check_moments(paths[:, -1], mean=8.0, scale=1.5)


def test_inverse_gaussian_process_sample_and_sample_at_moments() -> None:
    instance = ProcessType(mean=lambda x: 2 * x, scale=1.5, rng=np.random.default_rng(1))
    times = np.array([0.1, 0.7, 1.0])

    samples = np.array([instance.sample(4) for _ in range(40_000)])
    np.testing.assert_allclose(samples[:, -1].mean(), 2.0, rtol=0.02)
    np.testing.assert_allclose(samples[:, -1].var(), 2.0 / 1.5, rtol=0.05)

    samples_at = np.array([instance.sample_at(times) for _ in range(40_000)])
    np.testing.assert_allclose(samples_at.mean(axis=0), 2 * times, rtol=0.03)
    np.testing.assert_allclose(samples_at.var(axis=0), 2 * times / 1.5, rtol=0.08)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_inverse_gaussian_process_increases_with_small_steps(scale: float) -> None:
    samples = ProcessType(scale=scale, rng=np.random.default_rng(1)).sample(100_000)

    assert np.all(np.isfinite(samples))
    assert np.all(np.diff(samples) >= 0)


def test_inverse_gaussian_process_sample_at_one_value_per_time() -> None:
    times = np.array([0.1, 0.25, 0.7])
    samples = ProcessType(rng=np.random.default_rng(1)).sample_at(times)
    with_zero = ProcessType(rng=np.random.default_rng(1)).sample_at(np.insert(times, 0, 0.0))

    assert samples.shape == (3,)
    assert np.all(np.diff(samples, prepend=0.0) > 0)
    np.testing.assert_array_equal(with_zero, np.insert(samples, 0, 0.0))


@pytest.mark.parametrize("times", [[0.5, 0.2], [0.1, 0.7, 0.3], [0.1, 0.1], [-0.5, 0.5]])
def test_inverse_gaussian_process_sample_at_invalid_times(times: list[float]) -> None:
    with pytest.raises(ValueError, match="Times must be"):
        ProcessType().sample_at(np.array(times))
