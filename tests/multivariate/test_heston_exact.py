"""Exact sampling of the Heston model and of the models built on it."""

import math
from typing import Any

import numpy as np
import pytest

from samplepaths.multivariate import BatesModel, HestonModel, RoughHestonModel
from samplepaths.multivariate._heston_model.exact import _integrals

from .heston_reference import distribution_function, transform

KWARGS: dict[str, Any] = {
    "drift": 0.05,
    "speed": 2.0,
    "mean": 0.04,
    "vol": 0.3,
    "correlation": -0.7,
    "initial_variance": 0.09,
}

#: The variance is at or next to zero about half of the time.
AT_ZERO: dict[str, Any] = {
    "drift": 0.02,
    "speed": 0.5,
    "mean": 0.04,
    "vol": 1.0,
    "correlation": -0.9,
    "t": 10.0,
}

JUMPS: dict[str, Any] = {"rate": 0.8, "jump_mean": -0.1, "jump_volatility": 0.15}

#: Models, with the argument from which their transform is negligible.
MODELS: list[tuple[type[HestonModel], dict[str, Any], float]] = [
    (HestonModel, KWARGS, 150.0),
    (HestonModel, AT_ZERO, 300.0),
    (HestonModel, {**KWARGS, "vol": 0.6, "initial_variance": 0.0}, 1000.0),
    (HestonModel, {**KWARGS, "correlation": -1.0}, 300.0),
    (HestonModel, {"speed": 30.0, "vol": 1.5, "t": 4.0}, 60.0),
    (BatesModel, {**KWARGS, **JUMPS}, 150.0),
]


@pytest.mark.parametrize("n", [1, 4])
@pytest.mark.parametrize("model, kwargs, largest", MODELS)
def test_price_has_its_exact_distribution_whatever_the_step(
    model: type[HestonModel], kwargs: dict[str, Any], largest: float, n: int
) -> None:
    from scipy.stats import kstwobign

    paths = 50_000
    instance = model(**kwargs, rng=np.random.default_rng(1))
    logs = np.sort(np.log(instance.sample_paths_exact(n, paths, workers=2)[:, 0, -1]))

    first, last = np.quantile(logs, [1e-3, 1 - 1e-3]).tolist()
    grid = np.linspace(first, last, 500)
    expected = distribution_function(instance, grid, largest=largest)
    distance = np.abs(np.searchsorted(logs, grid, side="right") / paths - expected).max()
    assert kstwobign.sf(distance * math.sqrt(paths)) > 1e-3


@pytest.mark.parametrize("n", [1, 4])
@pytest.mark.parametrize("model, kwargs, largest", MODELS)
def test_price_and_variance_have_their_joint_transform(
    model: type[HestonModel], kwargs: dict[str, Any], largest: float, n: int
) -> None:
    paths = 50_000
    instance = model(**kwargs, rng=np.random.default_rng(2))
    final = instance.sample_paths_exact(n, paths)[:, :, -1]
    logs, variances = np.log(final[:, 0]), final[:, 1]

    for u in (1.0, 5.0):
        for w in (0.0, -10.0):
            values = np.exp(1j * u * logs + w * variances)
            error = abs(values.mean() - transform(instance, u, w))
            assert error < 4.5 * values.std() / math.sqrt(paths)


def test_the_approximate_method_needs_more_steps() -> None:
    # The comparison above is sharp enough to tell the two methods apart.
    instance = HestonModel(**AT_ZERO, rng=np.random.default_rng(1))
    logs = np.log(instance.sample_paths(4, 50_000)[:, 0, -1])

    grid = np.linspace(-2.0, 1.0, 200)
    expected = distribution_function(instance, grid, largest=300.0)
    measured = np.searchsorted(np.sort(logs), grid) / len(logs)
    assert np.abs(measured - expected).max() > 0.02


@pytest.mark.parametrize("speed", [1e-6, 0.5, 5.0, 60.0])
@pytest.mark.parametrize("count", [0, 3])
def test_integral_of_the_variance_given_its_ends(speed: float, count: int) -> None:
    # Pitman and Yor (1982) give the transform of the integral of a bridge.
    mean, vol, ends, paths, b = 0.5, 0.8, 0.7, 100_000, 1.5
    shape = 2.0 * speed * mean / vol**2 + 2.0 * count
    drawn = _integrals(
        np.random.default_rng(1),
        np.full((1, paths), ends),
        np.full((1, paths), float(count)),
        speed=speed,
        mean=mean,
        vol=vol,
    )

    faster = math.sqrt(speed**2 + 2.0 * vol**2 * b)
    ratio = faster / speed * math.exp((speed - faster) / 2)
    ratio *= math.expm1(-speed) / math.expm1(-faster)
    exponent = speed / math.tanh(speed / 2) - faster / math.tanh(faster / 2)
    expected = ratio**shape * math.exp(ends / vol**2 * exponent)
    values = np.exp(-b * drawn)
    assert abs(values.mean() - expected) < 4 * values.std() / math.sqrt(paths) + 1e-12


def test_sample_exact_shape() -> None:
    instance = HestonModel(**KWARGS)

    realization = instance.sample_exact(10, initial=50.0)
    assert realization.shape == (2, 11)
    assert realization[0, 0] == 50.0
    assert realization[1, 0] == 0.09
    assert instance.times.shape == (11,)
    paths = instance.sample_paths_exact(10, 40, initial=50.0, workers=2)
    assert paths.shape == (40, 2, 11)
    assert np.all(paths[:, 0, 0] == 50.0)
    assert np.all(paths[:, 1] >= 0)


def test_sample_exact_values() -> None:
    first = HestonModel(**KWARGS, rng=np.random.default_rng(5)).sample_exact(4)
    again = HestonModel(**KWARGS, rng=np.random.default_rng(5)).sample_exact(4)

    np.testing.assert_array_equal(first, again)


def test_sample_exact_with_threads_is_reproducible() -> None:
    first, again = (
        HestonModel(**KWARGS, rng=np.random.default_rng(5)).sample_paths_exact(2, 20_000, workers=4)
        for _ in range(2)
    )

    np.testing.assert_array_equal(first, again)


def test_sample_exact_invalid_arguments() -> None:
    instance = HestonModel(**KWARGS)

    with pytest.raises(ValueError):
        instance.sample_exact(0)
    with pytest.raises(ValueError):
        instance.sample_exact(4, initial=0.0)
    with pytest.raises(ValueError):
        instance.sample_paths_exact(4, 0)
    with pytest.raises(ValueError):
        instance.sample_paths_exact(4, 3, workers=0)


def test_rough_heston_model_has_no_exact_method() -> None:
    instance = RoughHestonModel()

    with pytest.raises(NotImplementedError):
        instance.sample_exact(4)
    with pytest.raises(NotImplementedError):
        instance.sample_paths_exact(4, 3)
