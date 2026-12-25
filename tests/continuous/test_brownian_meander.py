import numpy as np
import pytest

from samplepaths.continuous import BrownianMeander as ProcessType


def test_brownian_excursion_str_repr() -> None:
    instance = ProcessType(t=2.0)

    assert str(instance) == "Brownian meander on [0, 2.0]"
    assert repr(instance) == "BrownianMeander(t=2.0)"


def test_brownian_meander_sample_shape() -> None:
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
            [0.0, 0.33817703, 0.43730619, 1.06573627, 1.60145602, 1.94307116],
        ),
        (
            2.0,
            5,
            [0.0, 0.47825454, 0.61844435, 1.50717869, 2.26480083, 2.74791758],
        ),
    ],
)
def test_brownian_meander_sample_values(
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
            [0.0, 0.33817703, 0.43730619, 1.06573627, 1.60145602, 1.94307116],
        ),
        (
            2.0,
            5,
            [0.0, 0.47825454, 0.61844435, 1.50717869, 2.26480083, 2.74791758],
        ),
    ],
)
def test_brownian_meander_sample_at_values(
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


@pytest.mark.parametrize("sequence", [list, tuple])
def test_brownian_meander_sample_at_sequence(sequence: type) -> None:
    times = np.array([0.1, 0.5, 2.0])

    expected = ProcessType(rng=np.random.default_rng(1)).sample_at(times)
    samples = ProcessType(rng=np.random.default_rng(1)).sample_at(sequence(times))
    np.testing.assert_array_equal(samples, expected)

    ending = ProcessType(rng=np.random.default_rng(1)).sample_at_with_endpoint(sequence(times), 1.5)
    np.testing.assert_allclose(ending[-1], 1.5)
