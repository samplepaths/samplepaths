"""Tests of antithetic sampling with sample_paths."""

from typing import Any

import numpy as np
import pytest
from scipy.stats import kstest, lognorm, norm

import samplepaths
from samplepaths import GeometricBrownianMotion, WienerProcess

from .cases import CASES, IDS, flat, make

#: Processes which use other random numbers than normal ones, or which do not
#: change with the sign of the normal numbers. The others are supported.
UNSUPPORTED = {
    "BatesModel",
    "BernoulliProcess",
    "BesselProcess",
    "BilateralGammaProcess",
    "BrownianExcursion",
    "BrownianMeander",
    "CGMYProcess",
    "CauchyProcess",
    "ChineseRestaurantProcess",
    "CompoundPoissonProcess",
    "DirichletProcess",
    "DoubleHestonModel",
    "GammaProcess",
    "HawkesProcess",
    "HestonModel",
    "InverseGaussianProcess",
    "KouJumpDiffusion",
    "MarkovChain",
    "MertonJumpDiffusion",
    "MixedPoissonProcess",
    "MoranProcess",
    "NormalInverseGaussianProcess",
    "PoissonProcess",
    "RandomWalk",
    "SquaredBesselProcess",
    "TemperedStableSubordinator",
    "TwoFactorCoxIngersollRossModel",
    "VarianceGammaProcess",
}


@pytest.fixture(params=[1, 3])
def workers(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    """Number of threads, which are started for small batches as well."""
    import samplepaths.base.base_process as base_module

    monkeypatch.setattr(base_module, "_VALUES_PER_WORKER", 1)
    count: int = request.param
    return count


@pytest.mark.parametrize("name, kwargs", CASES, ids=IDS)
def test_antithetic_pairs_or_error(name: str, kwargs: dict[str, Any], workers: int) -> None:
    process = make(name, kwargs, seed=7)
    state = process.rng.bit_generator.state
    if name in UNSUPPORTED:
        with pytest.raises(NotImplementedError, match=r"[Aa]ntithetic sampling"):
            process.sample_paths(8, 40, workers, antithetic=True)
        assert process.rng.bit_generator.state == state
        return

    sampled = process.sample_paths(8, 40, workers, antithetic=True)
    ordinary = make(name, kwargs, seed=7).sample_paths(8, 20, workers)

    # The first half are ordinary realizations, the second half are others.
    assert sampled.shape == (40, *ordinary.shape[1:])
    # The last digit may differ: on some processors, functions such as exp round
    # a value differently depending on its place in an array.
    np.testing.assert_allclose(sampled[:20], ordinary, rtol=1e-12, atol=1e-12)
    differs = np.any(flat(sampled[20:]) != flat(sampled[:20]), axis=1)
    assert differs.all()


def test_antithetic_wiener_process_is_mirrored(workers: int) -> None:
    sampled = WienerProcess(rng=np.random.default_rng(3)).sample_paths(
        16, 50, workers, antithetic=True
    )

    np.testing.assert_array_equal(sampled[25:], -sampled[:25])


def test_antithetic_marginal_distribution_and_variance(workers: int) -> None:
    drift, volatility, strike = 0.05, 0.2, 1.05
    paths = 40_000
    gbm = GeometricBrownianMotion(drift=drift, volatility=volatility, rng=np.random.default_rng(5))
    last = gbm.sample_paths(8, paths, workers, antithetic=True)[:, -1]
    first, second = last[: paths // 2], last[paths // 2 :]

    exact = lognorm(s=volatility, scale=np.exp(drift - volatility**2 / 2)).cdf
    assert kstest(first, exact).pvalue > 0.001
    assert kstest(second, exact).pvalue > 0.001

    d1 = (np.log(1 / strike) + drift + volatility**2 / 2) / volatility
    call = np.exp(drift) * norm.cdf(d1) - strike * norm.cdf(d1 - volatility)
    # In theory the variance of the mean falls by about 1 / volatility**2 = 25.
    for values, mean, gain in (
        ((first, second), np.exp(drift), 20.0),
        ((np.maximum(first - strike, 0), np.maximum(second - strike, 0)), call, 1.3),
    ):
        pairs = (values[0] + values[1]) / 2
        error = pairs.std() / np.sqrt(len(pairs))
        assert abs(pairs.mean() - mean) < 4 * error
        # Compared with the same number of independent realizations.
        assert np.var(np.concatenate(values)) / 2 > gain * pairs.var()


def test_antithetic_needs_an_even_number_of_paths() -> None:
    with pytest.raises(ValueError, match="even"):
        WienerProcess().sample_paths(8, 5, antithetic=True)


def test_antithetic_covers_a_process_with_a_loop_over_sample() -> None:
    class Loop(samplepaths.base.BaseSequenceProcess):
        def sample(self, n: int) -> Any:
            drawn = np.empty(n)
            self.rng.standard_normal(out=drawn)
            return 2.0 + drawn + self.rng.normal(1.0, 0.0)

    sampled = Loop(rng=np.random.default_rng(1)).sample_paths(4, 6, antithetic=True)

    np.testing.assert_allclose(sampled[:3] + sampled[3:], 6.0)
