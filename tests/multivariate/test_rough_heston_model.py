import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.special import erfcx

import samplepaths.multivariate._rough_heston_model.hqe as hqe
from samplepaths.multivariate import HestonModel
from samplepaths.multivariate import RoughHestonModel as ProcessType
from samplepaths.multivariate._rough_heston_model.kernel import invert_laplace, kernel_on_grid

KWARGS: dict[str, Any] = {
    "drift": 0.0,
    "hurst": 0.1,
    "speed": 0.3,
    "mean": 0.02,
    "vol": 0.3,
    "correlation": -0.7,
    "initial_variance": 0.03,
}


@pytest.mark.parametrize(
    "kwargs, error_type",
    [
        ({"hurst": 0}, ValueError),
        ({"hurst": 0.6}, ValueError),
        ({"hurst": "a"}, TypeError),
        ({"speed": 0}, ValueError),
        ({"vol": 0}, ValueError),
        ({"correlation": 2}, ValueError),
        ({"initial_variance": -1}, ValueError),
    ],
)
def test_invalid_parameters(kwargs: dict[str, Any], error_type: type) -> None:
    with pytest.raises(error_type):
        ProcessType(**{**KWARGS, **kwargs})


def test_str_repr() -> None:
    instance = ProcessType(**KWARGS)

    assert str(instance) == (
        "Rough Heston model with drift=0.0, hurst=0.1, speed=0.3, mean=0.02, vol=0.3, "
        "correlation=-0.7 on [0, 1.0]"
    )
    assert repr(instance) == (
        "RoughHestonModel(drift=0.0, hurst=0.1, speed=0.3, mean=0.02, vol=0.3, "
        "correlation=-0.7, initial_variance=0.03, t=1.0)"
    )


@pytest.mark.parametrize("n", [1, 2, 100])
def test_sample_shape(n: int) -> None:
    instance = ProcessType(**KWARGS)

    assert instance.sample(n).shape == (2, n + 1)
    assert instance.times.shape == (n + 1,)
    assert instance.sample_paths(n, 5).shape == (5, 2, n + 1)
    assert np.all(instance.sample_paths(n, 40)[:, 1] >= 0)


def test_sample_values() -> None:
    kwargs = {**KWARGS, "vol": 0.08}
    samples = ProcessType(**kwargs, rng=np.random.default_rng(1234567890)).sample(4)

    np.testing.assert_allclose(
        samples[0], [1.00000000, 1.05597859, 1.06740148, 1.04838536, 1.01061034], atol=1e-7
    )
    np.testing.assert_allclose(
        samples[1], [0.03000000, 0.01929359, 0.01913283, 0.00660176, 0.02799474], atol=1e-7
    )


def test_sample_with_initial() -> None:
    instance = ProcessType(**KWARGS)

    assert instance.sample_with_initial(10, initial=50.0)[0, 0] == 50.0
    with pytest.raises(ValueError):
        instance.sample_with_initial(10, initial=0.0)


def test_sample_at_is_not_available() -> None:
    with pytest.raises(NotImplementedError):
        ProcessType(**KWARGS).sample_at([0.0, 1.0])
    with pytest.raises(NotImplementedError):
        ProcessType(**KWARGS).sample_at_with_initial([0.0, 1.0], 2.0)


def test_invert_laplace() -> None:
    times = np.array([1e-6, 1e-2, 1.0, 10.0])

    # The Mittag-Leffler functions of order 1/2 and 1.
    np.testing.assert_allclose(
        invert_laplace(lambda z: z**-0.5 / (z**0.5 + 2.0), times),
        erfcx(2.0 * np.sqrt(times)),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        invert_laplace(lambda z: 1.0 / (z + 2.0), times), np.exp(-2.0 * times), atol=1e-12
    )


def test_kernel_without_roughness_is_exponential() -> None:
    grid = kernel_on_grid(3, 0.5, hurst=0.5, speed=2.0, mean=0.04, vol=0.3, initial=0.09)

    times = np.array([0.0, 0.5, 1.0, 1.5])
    np.testing.assert_allclose(grid.means, 0.04 + 0.05 * np.exp(-2.0 * times), rtol=1e-10)
    np.testing.assert_allclose(grid.first, 0.15 * (1 - math.exp(-1.0)), rtol=1e-10)
    squares = 0.3**2 / 4.0 * -np.diff(np.exp(-4.0 * times))
    np.testing.assert_allclose(grid.first_squared, squares[0], rtol=1e-10)
    np.testing.assert_allclose(grid.later, np.sqrt(squares[1:] / 0.5), rtol=1e-10)


def test_kernel_with_almost_no_reversion_is_a_power() -> None:
    hurst = 0.1
    grid = kernel_on_grid(3, 0.5, hurst=hurst, speed=1e-12, mean=0.04, vol=0.3, initial=0.04)

    factor = 0.3 / math.gamma(hurst + 0.5)
    squares = factor**2 / (2 * hurst) * np.diff(np.array([0.0, 0.5, 1.0, 1.5]) ** (2 * hurst))
    np.testing.assert_allclose(grid.first, factor / (hurst + 0.5) * 0.5 ** (hurst + 0.5))
    np.testing.assert_allclose(grid.first_squared, squares[0], rtol=1e-6)
    np.testing.assert_allclose(grid.later, np.sqrt(squares[1:] / 0.5), rtol=1e-6)


def test_few_and_many_realizations_use_the_same_method(monkeypatch: pytest.MonkeyPatch) -> None:
    together = ProcessType(**KWARGS, rng=np.random.default_rng(3)).sample_paths(100, 40)

    monkeypatch.setattr(hqe, "_VECTORIZE_FROM_PATHS", 100)
    in_turn = ProcessType(**KWARGS, rng=np.random.default_rng(3)).sample_paths(100, 40)
    np.testing.assert_allclose(in_turn, together, rtol=1e-8, atol=1e-12)

    # Adding the past in blocks does not change the result.
    monkeypatch.setattr(hqe, "_BLOCK_STEPS", 1000)
    without_blocks = ProcessType(**KWARGS, rng=np.random.default_rng(3)).sample_paths(100, 40)
    np.testing.assert_allclose(without_blocks, in_turn, rtol=1e-8, atol=1e-12)


def test_mean_of_the_price_and_the_variance() -> None:
    instance = ProcessType(**{**KWARGS, "drift": 0.1}, rng=np.random.default_rng(1))
    paths = instance.sample_paths(32, 200_000, workers=4)
    grid = kernel_on_grid(32, 1 / 32, hurst=0.1, speed=0.3, mean=0.02, vol=0.3, initial=0.03)

    np.testing.assert_allclose(paths[:, 0, -1].mean(), math.exp(0.1), rtol=0.003)
    np.testing.assert_allclose(paths[:, 1].mean(axis=0), grid.means, rtol=0.03)


def test_without_roughness_it_is_the_heston_model() -> None:
    kwargs = {"speed": 2.0, "mean": 0.04, "vol": 0.3, "correlation": -0.7, "initial_variance": 0.09}
    rough = ProcessType(**kwargs, hurst=0.5, rng=np.random.default_rng(1))
    heston = HestonModel(**kwargs, rng=np.random.default_rng(2))
    first = rough.sample_paths(64, 200_000, workers=4)[:, :, -1]
    second = heston.sample_paths(64, 200_000, workers=4)[:, :, -1]

    np.testing.assert_allclose(first.mean(axis=0), second.mean(axis=0), rtol=0.01)
    np.testing.assert_allclose(first.std(axis=0), second.std(axis=0), rtol=0.01)
    np.testing.assert_allclose(np.corrcoef(first.T), np.corrcoef(second.T), atol=0.01)


def _characteristic_function(
    u: npt.NDArray[np.complex128], kwargs: dict[str, Any], steps: int = 400
) -> npt.NDArray[np.complex128]:
    """Characteristic function of the logarithm of the price at time 1.

    El Euch and Rosenbaum give it by a fractional Riccati equation, solved
    here with the method of Adams.
    """
    power = kwargs["hurst"] + 0.5
    speed, vol, correlation = kwargs["speed"], kwargs["vol"], kwargs["correlation"]

    def derivative(h: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
        linear = (1j * u * correlation * vol - speed) * h
        return np.asarray((-u * u - 1j * u) / 2 + linear + vol**2 / 2 * h * h)

    solution = np.zeros((steps + 1, len(u)), dtype=complex)
    slopes = np.zeros_like(solution)
    slopes[0] = derivative(solution[0])
    scale = steps**-power
    for i in range(steps):
        ages = np.arange(i, -1, -1.0)
        predictor = ((ages + 1) ** power - ages**power) @ slopes[: i + 1]
        corrector = (ages + 2) ** (power + 1) + ages ** (power + 1)
        corrector -= 2 * (ages + 1) ** (power + 1)
        corrector[0] = i ** (power + 1) - (i - power) * (i + 1) ** power
        guess = derivative(scale / math.gamma(power + 1) * predictor)
        solution[i + 1] = scale / math.gamma(power + 2) * (guess + corrector @ slopes[: i + 1])
        slopes[i + 1] = derivative(solution[i + 1])

    over_time = np.trapezoid(solution, dx=1 / steps, axis=0)
    slopes_over_time = np.trapezoid(slopes, dx=1 / steps, axis=0)
    exponent = speed * kwargs["mean"] * over_time + kwargs["initial_variance"] * slopes_over_time
    return np.asarray(np.exp(exponent))


@pytest.mark.parametrize("hurst", [0.1, 0.3])
def test_price_has_the_characteristic_function_of_the_model(hurst: float) -> None:
    kwargs = {**KWARGS, "hurst": hurst}
    u = np.array([1.0, 3.0, 6.0, 10.0], dtype=complex)
    expected = _characteristic_function(u, kwargs)

    instance = ProcessType(**kwargs, rng=np.random.default_rng(1))
    logs = np.log(instance.sample_paths(128, 100_000, workers=4)[:, 0, -1])
    measured = np.exp(1j * np.outer(logs, u)).mean(axis=0)

    np.testing.assert_allclose(measured, expected, atol=0.012)
