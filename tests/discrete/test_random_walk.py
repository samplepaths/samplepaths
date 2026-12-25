from typing import Any

import numpy as np
import pytest

from samplepaths.discrete import RandomWalk as ProcessType


@pytest.mark.parametrize(
    "steps, error_type",
    [
        (
            "invalid",
            TypeError,
        ),
        (
            -1,
            TypeError,
        ),
        (
            [1, "invalid", 3],
            TypeError,
        ),
    ],
)
def test_random_walk_invalid_steps(
    steps: Any,
    error_type: type,
) -> None:
    with pytest.raises(error_type):
        ProcessType(steps=steps)


@pytest.mark.parametrize(
    "steps, weights, error_type",
    [
        (
            [-1, 0, 1],
            "inv",
            TypeError,
        ),
        (
            [-1, 0, 1],
            -1,
            TypeError,
        ),
        (
            [-1, 0, 1],
            [1, "invalid", 3],
            TypeError,
        ),
        (
            [-1, 0, 1],
            [1, -1, 3],
            ValueError,
        ),
        (
            [-1, 0, 1],
            [1, 2],
            ValueError,
        ),
        (
            [-1, 0, 1],
            [0, 0, 0],
            ValueError,
        ),
        (
            [],
            None,
            ValueError,
        ),
    ],
)
def test_random_walk_invalid_weights(
    steps: Any,
    weights: Any,
    error_type: type,
) -> None:
    with pytest.raises(error_type):
        ProcessType(steps=steps, weights=weights)


def test_random_walk_str_repr() -> None:
    instance = ProcessType(steps=[-1, 0, 1])

    assert str(instance) == "Random walk steps = [-1.  0.  1.] and weights = [1. 1. 1.]"
    assert repr(instance) == "RandomWalk(steps=[-1.  0.  1.], weights=[1. 1. 1.])"


def test_random_walk_sample_shape() -> None:
    instance = ProcessType()
    n = 1000
    samples = instance.sample(n=n)

    assert samples.shape == (n + 1,)


@pytest.mark.parametrize(
    "steps, weights, n, expected",
    [
        (
            [-1, 0, 1],
            None,
            5,
            [0, 1, 0, 0, 1, 2],
        ),
        (
            [-1, 0, 1],
            [1, 2, 3],
            5,
            [0, 1, 0, 1, 2, 3],
        ),
    ],
)
def test_random_walk_sample_values(
    steps: list[float | int],
    weights: list[float | int] | None,
    n: int,
    expected: list[float],
) -> None:
    rng = np.random.default_rng(1234567890)

    instance = ProcessType(
        steps=steps,
        weights=weights,
        rng=rng,
    )

    samples = instance.sample(n=n)
    np.testing.assert_allclose(samples, expected, rtol=1e-6)


def test_random_walk_array_steps_and_weights() -> None:
    steps = [-1.0, 0.0, 1.0]
    weights = [1.0, 2.0, 3.0]
    from_lists = ProcessType(steps=steps, weights=weights, rng=np.random.default_rng(1))
    from_arrays = ProcessType(
        steps=np.array(steps), weights=np.array(weights), rng=np.random.default_rng(1)
    )

    np.testing.assert_array_equal(from_arrays.sample(20), from_lists.sample(20))


def test_random_walk_setting_weights_updates_probabilities() -> None:
    instance = ProcessType(steps=[-1, 1])
    instance.weights = np.array([0.0, 4.0])

    np.testing.assert_array_equal(instance.p, [0.0, 1.0])
    np.testing.assert_array_equal(instance.sample(3), [0, 1, 2, 3])


def test_random_walk_setting_probabilities_updates_weights() -> None:
    instance = ProcessType(steps=[-1, 1])
    instance.p = np.array([1.0, 0.0])

    np.testing.assert_array_equal(instance.weights, [1.0, 0.0])
    np.testing.assert_array_equal(instance.sample(3), [0, -1, -2, -3])


def test_random_walk_another_number_of_steps_needs_weights() -> None:
    instance = ProcessType(steps=[-1, 1])
    instance.steps = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="same length"):
        instance.sample(3)
    with pytest.raises(ValueError, match="same length"):
        instance.sample_paths(3, 2)

    instance.weights = np.array([0.0, 0.0, 1.0])
    np.testing.assert_array_equal(instance.sample(2), [0, 3, 6])
