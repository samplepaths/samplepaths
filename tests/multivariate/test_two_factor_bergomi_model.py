import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from samplepaths.multivariate import TwoFactorBergomiModel as ProcessType
from samplepaths.multivariate._two_factor_bergomi_model.factors import draw_steps

KWARGS: dict[str, Any] = {
    "drift": 0.05,
    "volvol": 1.5,
    "weight": 0.3,
    "speed": (4.0, 0.5),
    "factor_correlation": 0.4,
    "correlation": (-0.7, 0.1),
    "forward_variance": 0.04,
}


@pytest.mark.parametrize(
    "kwargs, error_type",
    [
        ({"drift": "a"}, TypeError),
        ({"volvol": -1}, ValueError),
        ({"volvol": "a"}, TypeError),
        ({"weight": 1.1}, ValueError),
        ({"weight": -0.1}, ValueError),
        ({"weight": "a"}, TypeError),
        ({"speed": (0, 1)}, ValueError),
        ({"speed": (1, 2, 3)}, ValueError),
        ({"factor_correlation": 1.5}, ValueError),
        ({"factor_correlation": -1}, ValueError),
        ({"correlation": (0.5, -1.5)}, ValueError),
        ({"correlation": (0.9, -0.9)}, ValueError),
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


def test_changed_factor_correlation_is_checked_with_the_others() -> None:
    instance = ProcessType(**{**KWARGS, "correlation": (0.8, 0.8)})
    with pytest.raises(ValueError):
        instance.factor_correlation = -0.5
    assert instance.factor_correlation == 0.4


def test_str_repr() -> None:
    instance = ProcessType(**KWARGS)

    assert str(instance) == (
        "Two-factor Bergomi model with drift=0.05, volvol=1.5, weight=0.3, speed=(4.0, 0.5), "
        "factor_correlation=0.4, correlation=(-0.7, 0.1) on [0, 1.0]"
    )
    assert repr(instance) == (
        "TwoFactorBergomiModel(drift=0.05, volvol=1.5, weight=0.3, speed=(4.0, 0.5), "
        "factor_correlation=0.4, correlation=(-0.7, 0.1), forward_variance=0.04, t=1.0)"
    )


@pytest.mark.parametrize("n", [1, 2, 100])
def test_sample_shape(n: int) -> None:
    instance = ProcessType(**KWARGS)
    samples = instance.sample(n)

    assert instance.components == ("price", "variance")
    assert samples.shape == (2, n + 1)
    np.testing.assert_array_equal(samples[:, 0], [1.0, 0.04])
    assert instance.times.shape == (n + 1,)
    assert instance.sample_paths(n, 5).shape == (5, 2, n + 1)


@pytest.mark.parametrize("n, error_type", [(0, ValueError), (-1, ValueError), (1.5, TypeError)])
def test_sample_invalid_n(n: Any, error_type: type) -> None:
    with pytest.raises(error_type):
        ProcessType(**KWARGS).sample(n)


def test_sample_values() -> None:
    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1234567890))
    samples = instance.sample(4)

    np.testing.assert_allclose(
        samples[0], [1.00000000, 1.16490045, 1.18431235, 1.14028965, 1.12225023], atol=1e-7
    )
    np.testing.assert_allclose(
        samples[1], [0.04000000, 0.01440986, 0.02487157, 0.01807563, 0.03964478], atol=1e-7
    )


def test_sample_at_values() -> None:
    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1234567890))
    samples = instance.sample_at([0.0, 0.1, 0.5, 2.0])

    np.testing.assert_allclose(
        samples[0], [1.00000000, 1.09896692, 1.17577592, 1.27437175], atol=1e-7
    )
    np.testing.assert_allclose(
        samples[1], [0.04000000, 0.01899623, 0.03410463, 0.02472840], atol=1e-7
    )


def test_sample_at_equal_times_gives_the_values_of_sample() -> None:
    equal = ProcessType(**KWARGS, rng=np.random.default_rng(1)).sample(8)
    chosen = ProcessType(**KWARGS, rng=np.random.default_rng(1)).sample_at(np.linspace(0, 1, 9))

    np.testing.assert_allclose(chosen, equal, rtol=1e-12)


def test_sample_with_initial() -> None:
    instance = ProcessType(**KWARGS)

    assert instance.sample_with_initial(10, initial=50.0)[0, 0] == 50.0
    paths = instance.sample_paths_with_initial(10, 40, initial=50.0, workers=2)
    assert paths.shape == (40, 2, 11)
    assert np.all(paths[:, 0, 0] == 50.0)
    with pytest.raises(ValueError):
        instance.sample_with_initial(10, initial=0.0)


def test_sample_at() -> None:
    instance = ProcessType(**KWARGS)

    assert instance.sample_at([0.5, 2.0]).shape == (2, 2)
    np.testing.assert_array_equal(instance.sample_at([0.0, 0.5])[:, 0], [1.0, 0.04])
    with pytest.raises(ValueError):
        instance.sample_at_with_initial([0.0, 1.0], initial=0.0)


@pytest.mark.parametrize("times", [[], [1.0, 0.5], [-1.0, 1.0], [0.5, 0.5], [[0.0, 1.0]]])
def test_sample_at_invalid_times(times: Any) -> None:
    with pytest.raises(ValueError):
        ProcessType(**KWARGS).sample_at(times)


def _log_variance_covariance(times: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Covariance of the logarithm of the variance, from the integrals of the kernels."""
    theta, rho = KWARGS["weight"], KWARGS["factor_correlation"]
    size = (1 - theta) ** 2 + theta**2 + 2 * rho * theta * (1 - theta)
    weights = (1 - theta, theta)
    covariance = np.zeros((len(times), len(times)))
    earlier, later = np.minimum.outer(times, times), np.maximum.outer(times, times)
    for i, a in enumerate(KWARGS["speed"]):
        for j, b in enumerate(KWARGS["speed"]):
            both = np.exp(-b * (later - earlier)) * (1 - np.exp(-(a + b) * earlier)) / (a + b)
            covariance += weights[i] * weights[j] * (1.0 if i == j else rho) * both
    return np.asarray(KWARGS["volvol"] ** 2 / size * covariance)


@pytest.mark.parametrize("n", [4, 32])
def test_variance_has_its_exact_mean_and_covariance_whatever_the_step(n: int) -> None:
    def forward_variance(time: float) -> float:
        return 0.04 + 0.03 * time

    instance = ProcessType(
        **{**KWARGS, "forward_variance": forward_variance}, rng=np.random.default_rng(1)
    )
    variances = instance.sample_paths(n, 200_000, workers=4)[:, 1, :: n // 4][:, 1:]
    times = np.array([0.25, 0.5, 0.75, 1.0])
    means = 0.04 + 0.03 * times
    covariance = _log_variance_covariance(times)
    logs = np.log(variances)

    np.testing.assert_allclose(variances.mean(axis=0), means, rtol=0.01)
    np.testing.assert_allclose(
        logs.mean(axis=0), np.log(means) - np.diag(covariance) / 2, atol=0.007
    )
    np.testing.assert_allclose(np.cov(logs.T), covariance, atol=0.005)


def test_sample_at_has_the_exact_covariance() -> None:
    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1))
    times = np.array([0.1, 0.5, 2.0])
    logs = np.log([instance.sample_at(times)[1] for _ in range(40_000)])
    covariance = _log_variance_covariance(times)

    np.testing.assert_allclose(np.cov(logs.T), covariance, atol=0.015)
    np.testing.assert_allclose(
        logs.mean(axis=0), math.log(0.04) - np.diag(covariance) / 2, atol=0.015
    )


def test_mean_of_the_price() -> None:
    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1))
    prices = instance.sample_paths(32, 200_000, workers=4)[:, 0]

    np.testing.assert_allclose(prices.mean(axis=0), np.exp(0.05 * instance.times), rtol=0.003)


def test_steps_have_the_covariance_of_the_integrals() -> None:
    speed, between, with_price = (4.0, 0.5), 0.4, (-0.7, 0.1)
    drawn = draw_steps(
        np.random.default_rng(1),
        np.array([0.5]),
        (1, 1_000_000),
        speed=speed,
        factor_correlation=between,
        correlation=with_price,
    )
    # The increment of the price is the integral of a kernel with speed zero.
    speeds = (*speed, 1e-9)
    correlations = np.array([[1, between, -0.7], [between, 1, 0.1], [-0.7, 0.1, 1]])
    sums = np.add.outer(speeds, speeds)
    expected = correlations * (1 - np.exp(-sums * 0.5)) / sums

    np.testing.assert_allclose(np.cov(np.vstack(drawn)), expected, atol=0.002)


def test_equal_factors_with_full_correlation_act_as_one() -> None:
    kwargs = {"speed": 2.0, "correlation": -1.0, "factor_correlation": 1.0}
    one = ProcessType(**kwargs, weight=0.0, rng=np.random.default_rng(1)).sample(50)
    two = ProcessType(**kwargs, weight=0.5, rng=np.random.default_rng(1)).sample(50)

    assert np.all(np.isfinite(two))
    np.testing.assert_allclose(one, two, rtol=1e-6)


def test_forward_variance_must_be_positive_at_every_time() -> None:
    with pytest.raises(ValueError):
        ProcessType(**{**KWARGS, "forward_variance": lambda t: 0.04 - t}).sample(10)


def test_without_volatility_of_the_variance_the_price_is_lognormal() -> None:
    instance = ProcessType(**{**KWARGS, "volvol": 0.0}, rng=np.random.default_rng(1))
    paths = instance.sample_paths(16, 100_000)

    np.testing.assert_allclose(paths[:, 1], 0.04)
    np.testing.assert_allclose(np.log(paths[:, 0, -1]).mean(), 0.03, atol=0.003)
    np.testing.assert_allclose(np.log(paths[:, 0, -1]).std(), 0.2, rtol=0.01)
