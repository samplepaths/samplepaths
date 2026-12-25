from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from samplepaths.discrete import DirichletProcess as ProcessType


@pytest.mark.parametrize(
    "base, error_type",
    [
        (
            "invalid",
            TypeError,
        ),
    ],
)
def test_dirichlet_process_invalid_base(
    base: Any,
    error_type: type,
) -> None:
    with pytest.raises(error_type):
        ProcessType(base=base)


@pytest.mark.parametrize(
    "alpha, error_type",
    [
        (
            "invalid",
            TypeError,
        ),
        (
            -1,
            ValueError,
        ),
        (
            0,
            ValueError,
        ),
    ],
)
def test_dirichlet_process_invalid_alpha(
    alpha: Any,
    error_type: type,
) -> None:
    with pytest.raises(error_type):
        ProcessType(alpha=alpha)


def test_dirichlet_process_str_repr() -> None:
    instance = ProcessType(
        base=lambda: 0.5,
        alpha=1,
    )

    assert "Dirichlet process with alpha=1" in str(instance)
    assert "DirichletProcess(alpha=1" in repr(instance)


def test_dirichlet_process_sample_shape() -> None:
    instance = ProcessType(alpha=1)
    n = 1000
    samples = instance.sample(n=n)

    assert samples.shape == (n,)


@pytest.mark.parametrize(
    "base, alpha, n, expected",
    [
        (
            lambda: 0.5,
            0.8,
            5,
            [0.5, 0.5, 0.5, 0.5, 0.5],
        ),
    ],
)
def test_dirichlet_process_sample_values(
    base: Callable[[], float],
    alpha: float,
    n: int,
    expected: list[float],
) -> None:
    rng = np.random.default_rng(1234567890)

    instance = ProcessType(
        base=base,
        alpha=alpha,
        rng=rng,
    )

    samples = instance.sample(n=n)
    np.testing.assert_allclose(samples, expected, rtol=1e-6)


def test_dirichlet_process_default_base_uses_the_current_generator() -> None:
    instance = ProcessType(rng=np.random.default_rng(1))
    instance.rng = np.random.default_rng(2)

    expected = ProcessType(rng=np.random.default_rng(2)).sample(20)
    np.testing.assert_array_equal(instance.sample(20), expected)


@pytest.mark.parametrize("n, error_type", [(0, ValueError), (-3, ValueError), (1.5, TypeError)])
def test_dirichlet_process_invalid_number_of_steps(n: Any, error_type: type) -> None:
    instance = ProcessType()
    with pytest.raises(error_type):
        instance.sample(n)
    with pytest.raises(error_type):
        instance.sample_paths(n, 2)
