import math
from typing import Any

import numpy as np
import pytest

from samplepaths.multivariate import HullWhiteTwoFactorModel as ProcessType
from samplepaths.multivariate._hull_white_two_factor_model.exact import (
    factor_response,
    step_covariances,
)

KWARGS: dict[str, Any] = {
    "speed": 1.5,
    "drift": 0.5,
    "vol": 0.3,
    "factor_speed": 0.8,
    "factor_vol": 0.2,
    "correlation": -0.4,
}


@pytest.mark.parametrize(
    "kwargs, error_type",
    [
        ({"speed": 0}, ValueError),
        ({"speed": "a"}, TypeError),
        ({"drift": "a"}, TypeError),
        ({"vol": -1}, ValueError),
        ({"vol": "a"}, TypeError),
        ({"factor_speed": 0}, ValueError),
        ({"factor_vol": -1}, ValueError),
        ({"correlation": 2}, ValueError),
        ({"correlation": "a"}, TypeError),
        ({"t": 0}, ValueError),
    ],
)
def test_invalid_parameters(kwargs: dict[str, Any], error_type: type) -> None:
    with pytest.raises(error_type):
        ProcessType(**{**KWARGS, **kwargs})


def test_str_repr() -> None:
    instance = ProcessType(**KWARGS)

    assert str(instance).startswith("Two-factor Hull-White model with speed=1")
    assert repr(instance).startswith("HullWhiteTwoFactorModel(speed=")
    assert repr(instance).endswith("-0.4, t=1.0)")


@pytest.mark.parametrize("n", [1, 2, 100])
def test_sample_shape(n: int) -> None:
    instance = ProcessType(**KWARGS)
    samples = instance.sample(n)

    assert instance.components == ("rate", "factor")
    assert samples.shape == (2, n + 1)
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
        samples[0], [0.00000000, -0.18089907, 0.04871035, 0.07886627, 0.31777512], rtol=1e-6
    )
    np.testing.assert_allclose(
        samples[1], [0.00000000, 0.13613878, 0.13325292, 0.08838602, 0.09019300], rtol=1e-6
    )


def test_sample_at_shape() -> None:
    instance = ProcessType(**KWARGS)

    assert instance.sample_at(np.array([0.0, 0.5, 2.0])).shape == (2, 3)
    assert instance.sample_at([0.5, 2.0]).shape == (2, 2)


@pytest.mark.parametrize("times", [[], [1.0, 0.5], [-1.0, 1.0], [0.5, 0.5], [[0.0, 1.0]]])
def test_sample_at_invalid_times(times: Any) -> None:
    with pytest.raises(ValueError):
        ProcessType(**KWARGS).sample_at(times)


def test_sample_at_is_reproducible() -> None:
    first = ProcessType(**KWARGS, rng=np.random.default_rng(5)).sample_at([0.1, 0.4, 3.0])
    again = ProcessType(**KWARGS, rng=np.random.default_rng(5)).sample_at([0.1, 0.4, 3.0])

    np.testing.assert_array_equal(first, again)


def test_sample_at_needs_a_constant_drift() -> None:
    with pytest.raises(NotImplementedError):
        ProcessType(**{**KWARGS, "drift": lambda t: 0.5}).sample_at([0.0, 1.0])


def test_sample_at_invalid_initial() -> None:
    with pytest.raises(TypeError):
        ProcessType(**KWARGS).sample_at_with_initial([0.0, 1.0], initial="a")  # type: ignore[arg-type]


@pytest.mark.parametrize("factor_speed", [0.8, 1.5, 1.5 + 1e-9, 6.0])
@pytest.mark.parametrize("step", [0.001, 0.5, 4.0])
def test_exact_step_is_that_of_the_matrix_exponential(factor_speed: float, step: float) -> None:
    from scipy.linalg import expm

    instance = ProcessType(**{**KWARGS, "factor_speed": factor_speed})
    noise = np.array([[0.09, -0.024], [-0.024, 0.04]])
    matrix = np.array([[-1.5, 1.0], [0.0, -factor_speed]])

    # Van Loan (1978): the covariance is a block of a matrix exponential. It
    # is taken over a short step and composed, as it overflows for long ones.
    parts = 64
    blocks = expm(np.block([[-matrix, noise], [np.zeros((2, 2)), matrix.T]]) * step / parts)
    decay = blocks[2:, 2:].T
    part = decay @ blocks[:2, 2:]
    covariance = np.zeros((2, 2))
    for _ in range(parts):
        covariance = decay @ covariance @ decay.T + part

    rate, shared, factor = step_covariances(instance, np.array([step]))
    np.testing.assert_allclose([rate[0], shared[0], factor[0]], covariance[[0, 0, 1], [0, 1, 1]])
    np.testing.assert_allclose(
        factor_response(1.5, factor_speed, np.array([step]))[0], expm(matrix * step)[0, 1]
    )


def test_sample_at_does_not_depend_on_the_times_in_between() -> None:
    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1))
    direct = np.array([instance.sample_at_with_initial([2.0], 0.1)[:, -1] for _ in range(40_000)])
    through = np.array(
        [instance.sample_at_with_initial([0.1, 0.5, 2.0], 0.1)[:, -1] for _ in range(40_000)]
    )

    level = 0.5 / 1.5
    for values in (direct, through):
        np.testing.assert_allclose(
            values.mean(axis=0), [level + (0.1 - level) * math.exp(-3.0), 0.0], atol=0.004
        )
    expected = [each[0] for each in step_covariances(instance, np.array([2.0]))]
    for values in (direct, through):
        measured = np.cov(values.T)
        np.testing.assert_allclose(measured[[0, 0, 1], [0, 1, 1]], expected, atol=0.0008)


def test_sample_at_agrees_with_many_small_steps() -> None:
    from scipy.stats import ks_2samp

    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1))
    exact = np.array(
        [instance.sample_at_with_initial([0.3, 1.0], 0.1)[:, -1] for _ in range(20_000)]
    )
    euler = instance.sample_paths_with_initial(512, 20_000, initial=0.1)[:, :, -1]

    assert ks_2samp(exact[:, 0], euler[:, 0]).pvalue > 1e-3
    assert ks_2samp(exact[:, 1], euler[:, 1]).pvalue > 1e-3


def test_sample_at_without_noise() -> None:
    instance = ProcessType(speed=2.0, drift=0.06, vol=0.0, factor_vol=0.0)
    rate, factor = instance.sample_at_with_initial([0.0, 1.0, 50.0], initial=0.01)

    assert np.all(factor == 0)
    np.testing.assert_allclose(rate, [0.01, 0.03 - 0.02 * math.exp(-2.0), 0.03])


def test_threads_give_reproducible_realizations() -> None:
    first = ProcessType(**KWARGS, rng=np.random.default_rng(5)).sample_paths(16, 20_000, workers=4)
    again = ProcessType(**KWARGS, rng=np.random.default_rng(5)).sample_paths(16, 20_000, workers=4)

    assert first.shape == (20_000, 2, 17)
    np.testing.assert_array_equal(first, again)


def test_sample_with_initial() -> None:
    instance = ProcessType(**KWARGS)

    realization = instance.sample_with_initial(10, initial=0.03)
    assert realization[0, 0] == 0.03
    assert realization[1, 0] == 0.0
    paths = instance.sample_paths_with_initial(10, 40, initial=0.03, workers=2)
    assert paths.shape == (40, 2, 11)
    assert np.all(paths[:, 0, 0] == 0.03)
    with pytest.raises(TypeError):
        instance.sample_with_initial(10, initial="a")  # type: ignore[arg-type]


def test_steps_follow_the_euler_method() -> None:
    instance = ProcessType(**KWARGS, t=2.0, rng=np.random.default_rng(3))
    rate, factor = instance.sample_with_initial(50, initial=0.1)

    # Recover the increments of the two Wiener processes from the factor,
    # then check the recurrence of the rate.
    delta_t = 2.0 / 50
    noise_factor = (factor[1:] - (1 - 0.8 * delta_t) * factor[:-1]) / 0.2
    noise_rate = (rate[1:] - rate[:-1] - (0.5 + factor[:-1] - 1.5 * rate[:-1]) * delta_t) / 0.3
    np.testing.assert_allclose(noise_factor.std(), math.sqrt(delta_t), rtol=0.4)
    np.testing.assert_allclose(noise_rate.std(), math.sqrt(delta_t), rtol=0.4)


def test_without_noise_the_rate_goes_to_its_level() -> None:
    instance = ProcessType(speed=2.0, drift=0.06, vol=0.0, factor_vol=0.0, t=10.0)
    rate, factor = instance.sample_with_initial(2000, initial=0.01)

    assert np.all(factor == 0)
    np.testing.assert_allclose(rate[-1], 0.03, rtol=1e-3)


def test_drift_given_as_a_function() -> None:
    constant = ProcessType(**KWARGS, rng=np.random.default_rng(1)).sample(20)
    function = ProcessType(**{**KWARGS, "drift": lambda t: 0.5}, rng=np.random.default_rng(1))

    assert function.drift(2.0) == 0.5
    np.testing.assert_allclose(function.sample(20), constant)


def test_moments() -> None:
    instance = ProcessType(**KWARGS, rng=np.random.default_rng(1))
    paths = instance.sample_paths_with_initial(256, 100_000, initial=0.1, workers=4)
    rate, factor = paths[:, 0, -1], paths[:, 1, -1]

    # The factor is an Ornstein-Uhlenbeck process started at zero.
    np.testing.assert_allclose(factor.mean(), 0.0, atol=0.003)
    np.testing.assert_allclose(factor.var(), 0.2**2 * (1 - math.exp(-1.6)) / 1.6, rtol=0.03)
    # The mean of the rate does not depend on the factor.
    np.testing.assert_allclose(
        rate.mean(), 0.5 / 1.5 + (0.1 - 0.5 / 1.5) * math.exp(-1.5), atol=0.003
    )


def test_correlation_of_the_two_noises() -> None:
    for correlation in (-0.9, 0.9):
        instance = ProcessType(
            **{**KWARGS, "correlation": correlation}, rng=np.random.default_rng(1)
        )
        paths = instance.sample_paths(4, 100_000)
        # After one step the rate and the factor only hold the first noises.
        measured = np.corrcoef(paths[:, 0, 1], paths[:, 1, 1])[0, 1]

        np.testing.assert_allclose(measured, correlation, atol=0.01)


def test_sample_at_time_zero_only() -> None:
    instance = ProcessType(**KWARGS)

    np.testing.assert_array_equal(instance.sample_at([0.0]), [[0.0], [0.0]])
    np.testing.assert_array_equal(instance.sample_at_with_initial([0.0], 0.3), [[0.3], [0.0]])
