import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from samplepaths.multivariate import DoubleHestonModel as ProcessType
from samplepaths.multivariate import HestonModel

KWARGS: dict[str, Any] = {
    "drift": 0.05,
    "speed": (4.0, 0.5),
    "mean": (0.02, 0.03),
    "vol": (0.5, 0.15),
    "correlation": (-0.8, 0.3),
    "initial_variance": (0.05, 0.01),
}


@pytest.mark.parametrize(
    "kwargs, error_type",
    [
        ({"drift": "a"}, TypeError),
        ({"speed": (0, 1)}, ValueError),
        ({"speed": "a"}, TypeError),
        ({"mean": (1, 0)}, ValueError),
        ({"mean": (1, 2, 3)}, ValueError),
        ({"vol": (0, 1)}, ValueError),
        ({"correlation": (0.5, -1.5)}, ValueError),
        ({"correlation": (0.1, 0.2, 0.3)}, ValueError),
        ({"correlation": "a"}, TypeError),
        ({"initial_variance": (-1, 1)}, ValueError),
        ({"t": 0}, ValueError),
    ],
)
def test_invalid_parameters(kwargs: dict[str, Any], error_type: type) -> None:
    with pytest.raises(error_type):
        ProcessType(**{**KWARGS, **kwargs})


def test_str_repr() -> None:
    instance = ProcessType(**KWARGS)

    assert str(instance) == (
        "Double Heston model with drift=0.05, speed=(4.0, 0.5), mean=(0.02, 0.03), "
        "vol=(0.5, 0.15), correlation=(-0.8, 0.3) on [0, 1.0]"
    )
    assert repr(instance) == (
        "DoubleHestonModel(drift=0.05, speed=(4.0, 0.5), mean=(0.02, 0.03), vol=(0.5, 0.15), "
        "correlation=(-0.8, 0.3), initial_variance=(0.05, 0.01), t=1.0)"
    )


def test_one_number_holds_for_both_variances() -> None:
    instance = ProcessType(speed=2.0, mean=0.03, vol=0.2, correlation=-0.5)

    assert instance.speed == (2.0, 2.0)
    assert instance.correlation == (-0.5, -0.5)
    assert instance.initial_variance == (0.03, 0.03)


@pytest.mark.parametrize("n", [1, 2, 100])
def test_sample_shape(n: int) -> None:
    instance = ProcessType(**KWARGS)
    samples = instance.sample(n)

    assert instance.components == ("price", "first variance", "second variance")
    assert samples.shape == (3, n + 1)
    np.testing.assert_array_equal(samples[:, 0], [1.0, 0.05, 0.01])
    assert instance.times.shape == (n + 1,)
    assert instance.sample_paths(n, 5).shape == (5, 3, n + 1)


@pytest.mark.parametrize("n, error_type", [(0, ValueError), (-1, ValueError), (1.5, TypeError)])
def test_sample_invalid_n(n: Any, error_type: type) -> None:
    with pytest.raises(error_type):
        ProcessType(**KWARGS).sample(n)


def test_sample_values() -> None:
    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1234567890))
    samples = instance.sample(4)

    np.testing.assert_allclose(
        samples[0], [1.00000000, 1.04855887, 1.02003802, 0.94397247, 0.93774100], atol=1e-7
    )
    np.testing.assert_allclose(
        samples[1], [0.05000000, 0.00561701, 0.00860546, 0.01304198, 0.00358668], atol=1e-7
    )
    np.testing.assert_allclose(
        samples[2], [0.01000000, 0.01478879, 0.01441242, 0.00790361, 0.00522003], atol=1e-7
    )


def test_sample_at_values() -> None:
    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1234567890))
    samples = instance.sample_at([0.0, 0.1, 0.5, 2.0])

    np.testing.assert_allclose(
        samples[0], [1.00000000, 1.03971934, 1.08224281, 1.21763076], atol=1e-7
    )
    np.testing.assert_allclose(
        samples[1], [0.05000000, 0.01790000, 0.01242225, 0.01961838], atol=1e-7
    )
    np.testing.assert_allclose(
        samples[2], [0.01000000, 0.00776139, 0.01051847, 0.00181462], atol=1e-7
    )


def test_sample_with_initial() -> None:
    instance = ProcessType(**KWARGS)

    assert instance.sample_with_initial(10, initial=50.0)[0, 0] == 50.0
    paths = instance.sample_paths_with_initial(10, 40, initial=50.0, workers=2)
    assert paths.shape == (40, 3, 11)
    assert np.all(paths[:, 0, 0] == 50.0)
    with pytest.raises(ValueError):
        instance.sample_with_initial(10, initial=0.0)


def test_sample_at() -> None:
    instance = ProcessType(**KWARGS)

    assert instance.sample_at([0.5, 2.0]).shape == (3, 2)
    np.testing.assert_array_equal(instance.sample_at([0.0, 0.5])[:, 0], [1.0, 0.05, 0.01])
    with pytest.raises(ValueError):
        instance.sample_at_with_initial([0.0, 1.0], initial=0.0)


@pytest.mark.parametrize("times", [[], [1.0, 0.5], [-1.0, 1.0], [0.5, 0.5], [[0.0, 1.0]]])
def test_sample_at_invalid_times(times: Any) -> None:
    with pytest.raises(ValueError):
        ProcessType(**KWARGS).sample_at(times)


def _exponent(
    u: npt.NDArray[np.complex128], speed: float, mean: float, vol: float, rho: float, v: float
) -> npt.NDArray[np.complex128]:
    """What one variance adds to the logarithm of the characteristic function at time 1."""
    b = speed - rho * vol * 1j * u
    d = np.sqrt(b * b + vol**2 * (1j * u + u * u))
    g = (b - d) / (b + d)
    decay = np.exp(-d)
    level = speed * mean / vol**2 * ((b - d) - 2 * np.log((1 - g * decay) / (1 - g)))
    return np.asarray(level + v * (b - d) / vol**2 * (1 - decay) / (1 - g * decay))


def _characteristic_function(u: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
    """Characteristic function of the logarithm of the price at time 1."""
    names = ("speed", "mean", "vol", "correlation", "initial_variance")
    exponents = [_exponent(u, *(KWARGS[name][index] for name in names)) for index in range(2)]
    return np.asarray(np.exp(1j * u * KWARGS["drift"] + exponents[0] + exponents[1]))


def test_price_has_the_characteristic_function_of_the_model() -> None:
    u = np.array([1.0, 3.0, 6.0, 10.0], dtype=complex)
    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1))
    logs = np.log(instance.sample_paths(64, 200_000, workers=4)[:, 0, -1])
    measured = np.exp(1j * np.outer(logs, u)).mean(axis=0)

    np.testing.assert_allclose(measured, _characteristic_function(u), atol=0.006)


def test_sample_at_has_the_characteristic_function_of_the_model() -> None:
    u = np.array([1.0, 3.0, 6.0, 10.0], dtype=complex)
    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1))
    times = np.linspace(0.0, 1.0, 33) ** 1.2
    logs = np.log([instance.sample_at(times)[0, -1] for _ in range(20_000)])
    measured = np.exp(1j * np.outer(logs, u)).mean(axis=0)

    np.testing.assert_allclose(measured, _characteristic_function(u), atol=0.02)


def test_moments_of_the_price_and_the_variances() -> None:
    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1))
    final = instance.sample_paths(32, 200_000, workers=4)[:, :, -1]

    np.testing.assert_allclose(final[:, 0].mean(), math.exp(0.05), rtol=0.003)
    for index in range(2):
        decay = math.exp(-KWARGS["speed"][index])
        mean = KWARGS["mean"][index]
        expected = mean + (KWARGS["initial_variance"][index] - mean) * decay
        np.testing.assert_allclose(final[:, index + 1].mean(), expected, rtol=0.01)
    assert abs(np.corrcoef(final[:, 1], final[:, 2])[0, 1]) < 0.01


def test_with_a_negligible_second_variance_it_is_the_heston_model() -> None:
    double = ProcessType(
        speed=(2.0, 1.0),
        mean=(0.04, 1e-12),
        vol=(0.3, 1e-6),
        correlation=(-0.7, 0.0),
        rng=np.random.default_rng(1),
    )
    heston = HestonModel(speed=2.0, mean=0.04, vol=0.3, correlation=-0.7)
    heston.rng = np.random.default_rng(1)

    np.testing.assert_allclose(double.sample(50)[:2], heston.sample(50), atol=1e-4)
