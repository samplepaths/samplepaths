from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from samplepaths.multivariate import CorrelatedBrownianMotions
from samplepaths.multivariate import CorrelatedFractionalBrownianMotions as ProcessType

KWARGS: dict[str, Any] = {"hurst": 0.3, "correlation": -0.6, "t": 2.0}
MATRIX = [[1.0, 0.5, 0.2], [0.5, 1.0, -0.3], [0.2, -0.3, 1.0]]


def covariance(times: npt.NDArray[np.float64], hurst: float) -> npt.NDArray[np.float64]:
    """Covariance matrix of one fractional Brownian motion at given times."""
    powers = times ** (2 * hurst)
    lags = np.abs(np.subtract.outer(times, times)) ** (2 * hurst)
    result: npt.NDArray[np.float64] = (np.add.outer(powers, powers) - lags) / 2
    return result


def check_covariances(
    values: npt.NDArray[np.float64], times: npt.NDArray[np.float64], process: ProcessType
) -> None:
    """Compare every covariance between components and times with the formula.

    :param values: realizations of shape ``(paths, components, times)``
    """
    paths = len(values)
    expected = np.kron(process.correlation, covariance(times, process.hurst))
    flat = values.reshape(paths, -1)
    variances = np.diag(expected)
    errors = np.sqrt((np.outer(variances, variances) + expected**2) / paths)
    assert np.max(np.abs(flat.T @ flat / paths - expected) / errors) < 5
    assert np.max(np.abs(flat.mean(axis=0)) / np.sqrt(variances / paths)) < 5


@pytest.mark.parametrize(
    "kwargs, error_type",
    [
        ({"hurst": 0.0}, ValueError),
        ({"hurst": 1.0}, ValueError),
        ({"hurst": "a"}, TypeError),
        ({"hurst": (0.3, 0.7)}, TypeError),
        ({"correlation": 1.5}, ValueError),
        ({"correlation": "a"}, TypeError),
        ({"correlation": [[1.0, 0.5], [0.2, 1.0]]}, ValueError),
        ({"correlation": [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]]}, ValueError),
        ({"t": 0}, ValueError),
    ],
)
def test_invalid_parameters(kwargs: dict[str, Any], error_type: type) -> None:
    with pytest.raises(error_type):
        ProcessType(**{**KWARGS, **kwargs})


def test_str_repr() -> None:
    instance = ProcessType(**KWARGS)

    assert str(instance) == "2 correlated fractional Brownian motions with Hurst 0.3 on [0, 2.0]"
    assert repr(instance) == (
        "CorrelatedFractionalBrownianMotions(hurst=0.3,"
        " correlation=[[1.0, -0.6], [-0.6, 1.0]], t=2.0)"
    )


@pytest.mark.parametrize("n", [1, 2, 100])
def test_sample_shape(n: int) -> None:
    instance = ProcessType(hurst=0.7, correlation=MATRIX)

    assert instance.components == ("motion 1", "motion 2", "motion 3")
    assert instance.sample(n).shape == (3, n + 1)
    assert instance.times.shape == (n + 1,)
    assert instance.sample_paths(n, 5).shape == (5, 3, n + 1)


@pytest.mark.parametrize("n, error_type", [(0, ValueError), (-1, ValueError), (1.5, TypeError)])
def test_sample_invalid_n(n: Any, error_type: type) -> None:
    with pytest.raises(error_type):
        ProcessType(**KWARGS).sample(n)


def test_sample_values() -> None:
    samples = ProcessType(**KWARGS, rng=np.random.default_rng(1234567890)).sample(4)

    np.testing.assert_allclose(
        samples[0], [0.0, -0.0999953483, 1.1171318192, 1.2379862372, 1.3434352053], rtol=1e-6
    )
    np.testing.assert_allclose(
        samples[1], [0.0, 0.7002146919, 0.1677494121, 0.6673543542, 1.028520475], rtol=1e-6
    )


def test_sample_at_values() -> None:
    samples = ProcessType(**KWARGS, rng=np.random.default_rng(1234567890)).sample_at([0.5, 2.0])

    np.testing.assert_allclose(samples, [[1.3329891659, 0.3081314574], [0.1402654915, 0.9097449256]], rtol=1e-6)


def test_sample_at_shape() -> None:
    instance = ProcessType(**KWARGS)

    with_zero = instance.sample_at([0.0, 0.5, 2.0])
    assert with_zero.shape == (2, 3)
    assert np.all(with_zero[:, 0] == 0)
    assert instance.sample_at([0.5, 2.0]).shape == (2, 2)


@pytest.mark.parametrize("times", [[], [1.0, 0.5], [-1.0, 1.0], [0.5, 0.5], [[0.0, 1.0]]])
def test_sample_at_invalid_times(times: Any) -> None:
    with pytest.raises(ValueError):
        ProcessType(**KWARGS).sample_at(times)


def test_threads_give_reproducible_realizations() -> None:
    first = ProcessType(**KWARGS, rng=np.random.default_rng(5)).sample_paths(16, 20_000, workers=4)
    again = ProcessType(**KWARGS, rng=np.random.default_rng(5)).sample_paths(16, 20_000, workers=4)

    np.testing.assert_array_equal(first, again)


def test_changed_parameters_are_used() -> None:
    changed = ProcessType(rng=np.random.default_rng(5))
    changed.sample(8)
    changed.hurst, changed.correlation, changed.t = 0.3, -0.6, 2.0  # type: ignore[assignment]
    changed.rng = np.random.default_rng(6)

    expected = ProcessType(**KWARGS, rng=np.random.default_rng(6)).sample(8)
    np.testing.assert_array_equal(changed.sample(8), expected)


@pytest.mark.parametrize("hurst", [0.1, 0.3, 0.5, 0.8])
@pytest.mark.parametrize("correlation", [-0.6, MATRIX])
def test_covariances_match_the_formula(hurst: float, correlation: Any) -> None:
    instance = ProcessType(
        hurst=hurst, correlation=correlation, t=2.0, rng=np.random.default_rng(1)
    )
    paths = instance.sample_paths(8, 200_000, workers=4)

    assert np.all(paths[:, :, 0] == 0)
    check_covariances(paths[:, :, 1:], instance.times[1:], instance)


@pytest.mark.parametrize("hurst", [0.1, 0.8])
def test_sample_at_covariances_match_the_formula(hurst: float) -> None:
    instance = ProcessType(hurst=hurst, correlation=0.7, rng=np.random.default_rng(2))
    times = np.array([0.1, 0.15, 1.0, 3.0])
    values = np.array([instance.sample_at(times) for _ in range(20_000)])

    check_covariances(values, times, instance)


@pytest.mark.parametrize("hurst", [0.01, 0.3, 0.5, 0.8, 0.999])
def test_sample_at_uses_the_covariance_of_the_increments(hurst: float) -> None:
    steps = np.array([0.1, 1e-6, 0.5, 2.0, 0.01, 0.01])
    root = ProcessType(hurst=hurst)._increments_root(steps)
    to_values = np.tril(np.ones((6, 6)))

    np.testing.assert_allclose(
        to_values @ root.T @ root @ to_values.T, covariance(np.cumsum(steps), hurst), rtol=1e-7
    )


def test_a_hurst_parameter_of_one_half_gives_brownian_motions() -> None:
    fractional = ProcessType(hurst=0.5, correlation=MATRIX, rng=np.random.default_rng(3))
    ordinary = CorrelatedBrownianMotions(correlation=MATRIX, rng=np.random.default_rng(3))

    np.testing.assert_allclose(fractional.sample(20), ordinary.sample(20), atol=1e-12)


@pytest.mark.parametrize("correlation", [1.0, -1.0])
def test_perfectly_correlated_motions(correlation: float) -> None:
    instance = ProcessType(hurst=0.3, correlation=correlation, rng=np.random.default_rng(1))

    for first, second in (instance.sample(50), instance.sample_at([0.1, 0.5, 2.0])):
        np.testing.assert_allclose(second, correlation * first, atol=1e-12)
