"""
Correlated fractional Brownian motions
======================================

Two fractional Brownian motions with the same Hurst parameter and a
correlation of 0.8. The Hurst parameter sets how rough both of them are, and
the correlation how closely they move together.
"""

import matplotlib.pyplot as plt
import numpy as np

from samplepaths import CorrelatedFractionalBrownianMotions

fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
for ax, hurst in zip(axes, (0.2, 0.5, 0.8), strict=True):
    motions = CorrelatedFractionalBrownianMotions(
        hurst=hurst, correlation=0.8, rng=np.random.default_rng(163)
    )
    first, second = motions.sample(1000)
    ax.plot(motions.times, first)
    ax.plot(motions.times, second)
    ax.set_title(f"hurst = {hurst}")
    ax.set_xlabel("Time")
plt.show()

# %%
# The covariance of the first motion at time 1 and the second at time 2 is
# the correlation times the covariance of a single motion at these times.

hurst, correlation = 0.8, 0.8
motions = CorrelatedFractionalBrownianMotions(
    hurst=hurst, correlation=correlation, t=2, rng=np.random.default_rng(164)
)
paths = motions.sample_paths(16, paths=100_000)
print(f"simulated: {np.mean(paths[:, 0, 8] * paths[:, 1, 16]):.3f}")
print(f"formula:   {correlation / 2 * (1 + 2 ** (2 * hurst) - 1):.3f}")
