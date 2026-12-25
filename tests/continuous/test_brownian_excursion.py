import numpy as np
import pytest

from samplepaths.continuous import BrownianExcursion as ProcessType


def test_brownian_excursion_str_repr() -> None:
    instance = ProcessType(t=2.0)

    assert str(instance) == "Brownian excursion on [0, 2.0]"
    assert repr(instance) == "BrownianExcursion(t=2.0)"


def test_brownian_excursion_sample_shape() -> None:
    instance = ProcessType(t=1.0)
    n = 1000
    samples = instance.sample(n=n)

    assert samples.shape == (n + 1,)

    t = np.linspace(0, 1.0, n + 1)
    samples_at = instance.sample_at(times=t)

    assert samples_at.shape == (n + 1,)


@pytest.mark.parametrize(
    "t, n, expected",
    [
        (
            1.0,
            5,
            [0.0, 0.48257157, 0.86948976, 0.07813982, 0.20696657, 0.0],
        ),
        (
            2.0,
            5,
            [0.0, 0.68245926, 1.22964421, 0.1105064, 0.29269494, 0.0],
        ),
    ],
)
def test_brownian_excursion_sample_values(
    t: float,
    n: int,
    expected: list[float],
) -> None:
    rng = np.random.default_rng(1234567890)

    instance = ProcessType(t=t, rng=rng)

    samples = instance.sample(n=n)
    np.testing.assert_allclose(samples, expected, rtol=1e-6)


@pytest.mark.parametrize(
    "t, n, expected",
    [
        (
            1.0,
            5,
            [0.0, 0.90151052, 0.71739504, 0.89254319, 0.40860383, 0.0],
        ),
        (
            2.0,
            5,
            [0.0, 1.2749284, 1.01454979, 1.26224669, 0.57785308, 0.0],
        ),
    ],
)
def test_brownian_excursion_sample_at_values(
    t: float,
    n: int,
    expected: list[float],
) -> None:
    rng = np.random.default_rng(1234567890)

    instance = ProcessType(
        t=t,
        rng=rng,
    )

    times = np.linspace(0, t, n + 1)
    samples_at = instance.sample_at(times=times)
    np.testing.assert_allclose(samples_at, expected, rtol=1e-6)


@pytest.mark.parametrize(
    "times",
    [
        [0.1, 0.2, 0.6, 0.9, 2.0],
        [0.0, 0.5, 1.0, 1.5, 2.0],
    ],
)
def test_brownian_excursion_sample_at_moments(times: list[float]) -> None:
    instance = ProcessType(t=2.0, rng=np.random.default_rng(1))
    samples = np.array([instance.sample_at(np.array(times)) for _ in range(40_000)])

    # The value at time s is the norm of three normal variates with the
    # variance s (t - s) / t of a bridge.
    variances = np.array(times) * (2.0 - np.array(times)) / 2.0
    np.testing.assert_allclose(samples.mean(axis=0), np.sqrt(8 * variances / np.pi), rtol=0.01)
    np.testing.assert_allclose(samples.var(axis=0), (3 - 8 / np.pi) * variances, rtol=0.04)
    assert np.all(samples[:, -1] == 0.0)


def test_brownian_excursion_sample_approaches_the_excursion() -> None:
    samples = ProcessType(rng=np.random.default_rng(1)).sample_paths(2048, 10_000)

    np.testing.assert_allclose(samples[:, 1024].mean(), np.sqrt(2 / np.pi), rtol=0.03)
    np.testing.assert_allclose(samples[:, 1024].var(), (3 - 8 / np.pi) / 4, rtol=0.05)
