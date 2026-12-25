"""
Two-factor Bergomi model
========================

A price whose variance is lognormal and driven by a fast and a slow factor.
"""

import matplotlib.pyplot as plt
import numpy as np

from samplepaths import TwoFactorBergomiModel

fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, sharey=True)
for index, (weight, label) in enumerate(
    ((0.0, "fast factor only"), (0.3, "both factors"), (1.0, "slow factor only"))
):
    model = TwoFactorBergomiModel(
        volvol=1.5, weight=weight, speed=(12.0, 0.3), t=3, rng=np.random.default_rng(191)
    )
    price, variance = model.sample(1500)
    axes[index].plot(model.times, np.sqrt(variance), color=f"C{index}", label=label)
    axes[index].set_ylabel("Volatility")
    axes[index].legend()
axes[-1].set_xlabel("Years")
plt.show()

# %%
# The mean of the variance is the forward variance, a number or a function of
# time. The logarithm of the variance spreads quickly at first, because of the
# fast factor, and slowly later.


def forward_variance(time: float) -> float:
    """Return the expected variance at a time."""
    return 0.03 + 0.03 * np.exp(-2.0 * time)


model = TwoFactorBergomiModel(
    volvol=1.5,
    weight=0.3,
    speed=(12.0, 0.3),
    forward_variance=forward_variance,
    t=3,
    rng=np.random.default_rng(192),
)
variances = model.sample_paths(150, paths=50_000)[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
axes[0].plot(model.times, variances.mean(axis=0), label="mean of 50,000 realizations")
axes[0].plot(
    model.times,
    [forward_variance(time) for time in model.times],
    linestyle="--",
    color="gray",
    label="forward variance",
)
axes[0].set_ylabel("Variance")
axes[0].legend()
axes[1].plot(model.times, np.log(variances).std(axis=0))
axes[1].set_ylabel("Std. deviation of log variance")
for ax in axes:
    ax.set_xlabel("Years")
fig.tight_layout()
plt.show()
