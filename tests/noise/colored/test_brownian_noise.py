import numpy as np
import pytest

from samplepaths.noise import BrownianNoise as ProcessType


def test_brownian_noise_str_repr() -> None:
    instance = ProcessType(t=2.0)

    assert str(instance) == "Colored noise generator with exponent 2 on interval [0, 2.0]"
    assert repr(instance) == "ColoredNoise(beta=2, t=2.0)"


def test_brownian_noise_sample_shape() -> None:
    instance = ProcessType(t=1.0)
    n = 1000
    samples = instance.sample(n=n)

    assert samples.shape == (n,)


@pytest.mark.parametrize(
    "t, n, expected",
    [
        (
            2.0,
            5,
            [-0.82374767, -0.07248718, 1.00142563, 0.33970522, -0.44489601],
        ),
    ],
)
def test_brownian_noise_sample_values(
    t: float,
    n: int,
    expected: list[float],
) -> None:
    rng = np.random.default_rng(1234567890)

    instance = ProcessType(
        t=t,
        rng=rng,
    )

    samples = instance.sample(n=n)

    assert np.allclose(samples, expected, atol=1e-5)
