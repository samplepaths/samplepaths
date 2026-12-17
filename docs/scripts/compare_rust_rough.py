"""Compare the rough Bergomi models of samplepaths and of stochastic-rs.

Version 2.6.2 of stochastic-rs leaves the factor sqrt(2H) out of the process
which drives the variance, so this comparison needs version 3, whose other
processes have signatures which ``compare_rust_outputs.py`` does not know
yet::

    uv run --with stochastic-rs==3.0.0rc5 python docs/scripts/compare_rust_rough.py

The rough Heston model of stochastic-rs is an approximation of its own and
is not compared.
"""

import numpy as np
import stochastic_rs as rs
from _rust.shared import final_components
from scipy.stats import ks_2samp

import samplepaths as sp

STEPS = 256
COUNT = 40_000


def main() -> None:
    """Run the comparison and print the results."""
    # stochastic-rs takes the volatility at time zero, not the variance.
    theirs = final_components(
        rs.PyRoughBergomi(0.1, 1.5, 0.05, -0.7, STEPS + 1, 0.2, 1.0, 1.0), COUNT
    )
    model = sp.RoughBergomiModel(
        drift=0.05,
        hurst=0.1,
        volvol=1.5,
        correlation=-0.7,
        forward_variance=0.04,
        rng=np.random.default_rng(2026),
    )
    ours = model.sample_paths(STEPS, COUNT)[:, :, -1]
    for index, component in enumerate(model.components):
        first, second = np.log(theirs[index]), np.log(ours[:, index])
        print(
            f"final logarithm of the {component}: "
            f"means {first.mean():.3f}, {second.mean():.3f}; "
            f"standard deviations {first.std():.2f}, {second.std():.2f}; "
            f"p-value {ks_2samp(first, second).pvalue:.2f}"
        )


if __name__ == "__main__":
    main()
