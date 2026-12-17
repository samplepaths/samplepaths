import math
from typing import Any

import numpy as np
import pytest

from samplepaths.multivariate import RoughBergomiModel as ProcessType
from samplepaths.multivariate._rough_bergomi_model.volterra import exact_values, hybrid_scheme

KWARGS: dict[str, Any] = {
    "drift": 0.05,
    "hurst": 0.1,
    "volvol": 1.5,
    "correlation": -0.7,
    "forward_variance": 0.04,
}


@pytest.mark.parametrize(
    "kwargs, error_type",
    [
        ({"drift": "a"}, TypeError),
        ({"hurst": 0}, ValueError),
        ({"hurst": 0.6}, ValueError),
        ({"hurst": "a"}, TypeError),
        ({"volvol": -1}, ValueError),
        ({"volvol": "a"}, TypeError),
        ({"correlation": -1.5}, ValueError),
        ({"correlation": "a"}, TypeError),
        ({"forward_variance": 0}, ValueError),
        ({"forward_variance": "a"}, TypeError),
        ({"forward_variance": lambda t, x: t}, ValueError),
        ({"t": 0}, ValueError),
    ],
)
def test_invalid_parameters(kwargs: dict[str, Any], error_type: type) -> None:
    with pytest.raises(error_type):
        ProcessType(**{**KWARGS, **kwargs})


def test_str_repr() -> None:
    instance = ProcessType(**KWARGS)

    assert str(instance) == (
        "Rough Bergomi model with drift=0.05, hurst=0.1, volvol=1.5, correlation=-0.7 on [0, 1.0]"
    )
    assert repr(instance) == (
        "RoughBergomiModel(drift=0.05, hurst=0.1, volvol=1.5, correlation=-0.7, "
        "forward_variance=0.04, t=1.0)"
    )


@pytest.mark.parametrize("n", [1, 2, 3, 100])
def test_sample_shape(n: int) -> None:
    instance = ProcessType(**KWARGS)
    samples = instance.sample(n)

    assert instance.components == ("price", "variance")
    assert samples.shape == (2, n + 1)
    assert instance.times.shape == (n + 1,)
    assert instance.sample_paths(n, 5).shape == (5, 2, n + 1)


@pytest.mark.parametrize("n, error_type", [(0, ValueError), (-1, ValueError), (1.5, TypeError)])
def test_sample_invalid_n(n: Any, error_type: type) -> None:
    with pytest.raises(error_type):
        ProcessType(**KWARGS).sample(n)


def test_sample_values() -> None:
    samples = ProcessType(**KWARGS, rng=np.random.default_rng(1234567890)).sample(4)

    np.testing.assert_allclose(
        samples[0], [1.00000000, 1.14188141, 1.15530216, 1.14473382, 1.14274348], atol=1e-7
    )
    np.testing.assert_allclose(
        samples[1], [0.04000000, 0.00393414, 0.00694850, 0.00190032, 0.01578816], atol=1e-7
    )


def test_sample_with_initial() -> None:
    instance = ProcessType(**KWARGS)

    assert instance.sample_with_initial(10, initial=50.0)[0, 0] == 50.0
    paths = instance.sample_paths_with_initial(10, 40, initial=50.0, workers=2)
    assert paths.shape == (40, 2, 11)
    assert np.all(paths[:, 0, 0] == 50.0)
    with pytest.raises(ValueError):
        instance.sample_with_initial(10, initial=0.0)


@pytest.mark.parametrize("hurst", [0.05, 0.3, 0.5])
def test_hybrid_scheme_has_the_exact_covariance(hurst: float) -> None:
    # The exact values are checked against the formulas below.
    rng = np.random.default_rng(1)
    n, paths = 6, 200_000
    hybrid = np.hstack(hybrid_scheme(rng, n, paths, hurst=hurst, delta_t=0.5))
    steps = np.full(n, 0.5)
    exact = np.array([np.hstack(exact_values(rng, steps, hurst=hurst)) for _ in range(20_000)])

    np.testing.assert_allclose(np.cov(hybrid.T), np.cov(exact.T), atol=0.12)
    np.testing.assert_allclose(
        hybrid[:, :n].var(axis=0), np.cumsum(steps) ** (2 * hurst), rtol=0.015
    )


def test_exact_values_have_the_covariance_of_the_integrals() -> None:
    from scipy.integrate import quad

    hurst, steps = 0.2, np.array([0.1, 0.7, 2.0])
    rng = np.random.default_rng(1)
    values = np.array([np.hstack(exact_values(rng, steps, hurst=hurst)) for _ in range(100_000)])
    covariance = np.cov(values.T)

    def kernel(time: float, at: float) -> float:
        return float(math.sqrt(2 * hurst) * (time - at) ** (hurst - 0.5))

    # The times are 0.1, 0.8 and 2.8.
    both, _ = quad(lambda s: kernel(0.8, s) * kernel(2.8, s), 0, 0.8)
    with_increment, _ = quad(lambda s: kernel(2.8, s), 0.1, 0.8)
    np.testing.assert_allclose(covariance[1, 2], both, atol=0.02)
    np.testing.assert_allclose(covariance[2, 4], with_increment, atol=0.02)
    np.testing.assert_allclose(np.diag(covariance)[:3], [0.1**0.4, 0.8**0.4, 2.8**0.4], rtol=0.03)


def test_without_roughness_the_process_is_its_wiener_process() -> None:
    rng = np.random.default_rng(1)
    values, increments = hybrid_scheme(rng, 10, 3, hurst=0.5, delta_t=0.1)
    at_times, between = exact_values(rng, np.array([0.1, 0.5, 2.0]), hurst=0.5)

    np.testing.assert_allclose(values, np.cumsum(increments, axis=1), atol=1e-7)
    np.testing.assert_allclose(at_times, np.cumsum(between), atol=1e-7)


def test_mean_of_the_price_and_the_variance() -> None:
    def forward_variance(time: float) -> float:
        return 0.04 + 0.03 * time

    instance = ProcessType(
        **{**KWARGS, "forward_variance": forward_variance, "volvol": 1.0},
        rng=np.random.default_rng(1),
    )
    paths = instance.sample_paths(32, 200_000, workers=4)

    np.testing.assert_allclose(paths[:, 0, -1].mean(), math.exp(0.05), rtol=0.003)
    np.testing.assert_allclose(paths[:, 1].mean(axis=0), 0.04 + 0.03 * instance.times, rtol=0.02)
    # The logarithm of the variance is normal.
    np.testing.assert_allclose(np.log(paths[:, 1, -1]).mean(), math.log(0.07) - 0.5, atol=0.01)
    np.testing.assert_allclose(np.log(paths[:, 1, -1]).std(), 1.0, rtol=0.01)


def test_forward_variance_must_be_positive_at_every_time() -> None:
    with pytest.raises(ValueError):
        ProcessType(**{**KWARGS, "forward_variance": lambda t: 0.04 - t}).sample(10)


def test_without_volatility_of_the_variance_the_price_is_lognormal() -> None:
    instance = ProcessType(**{**KWARGS, "volvol": 0.0}, rng=np.random.default_rng(1))
    paths = instance.sample_paths(16, 100_000)

    np.testing.assert_allclose(paths[:, 1], 0.04)
    np.testing.assert_allclose(np.log(paths[:, 0, -1]).mean(), 0.03, atol=0.003)
    np.testing.assert_allclose(np.log(paths[:, 0, -1]).std(), 0.2, rtol=0.01)


def test_sample_at() -> None:
    instance = ProcessType(**KWARGS)

    assert instance.sample_at(np.array([0.0, 0.5, 2.0])).shape == (2, 3)
    assert instance.sample_at([0.5, 2.0]).shape == (2, 2)
    assert instance.sample_at([0.0, 0.5])[0, 0] == 1.0
    with pytest.raises(ValueError):
        instance.sample_at_with_initial([0.0, 1.0], initial=0.0)


@pytest.mark.parametrize("times", [[], [1.0, 0.5], [-1.0, 1.0], [0.5, 0.5], [[0.0, 1.0]]])
def test_sample_at_invalid_times(times: Any) -> None:
    with pytest.raises(ValueError):
        ProcessType(**KWARGS).sample_at(times)


def test_sample_at_has_the_distribution_of_sample() -> None:
    from scipy.stats import ks_2samp

    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1))
    times = np.linspace(0.0, 1.0, 17)
    chosen = np.array([instance.sample_at_with_initial(times, 2.0) for _ in range(20_000)])
    equal = instance.sample_paths_with_initial(16, 20_000, initial=2.0)

    assert ks_2samp(chosen[:, 0, -1], equal[:, 0, -1]).pvalue > 1e-3
    assert ks_2samp(chosen[:, 1, -1], equal[:, 1, -1]).pvalue > 1e-3
