"""
Rough Bergomi model
===================

A price whose variance is lognormal and rough. The Hurst parameter sets how
rough: measured volatility suggests a value near 0.1.
"""

import matplotlib.pyplot as plt
import numpy as np

from samplepaths import RoughBergomiModel

fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
for index, hurst in enumerate((0.5, 0.1)):
    model = RoughBergomiModel(
        hurst=hurst,
        volvol=1.2,
        correlation=-0.7,
        forward_variance=0.04,
        rng=np.random.default_rng(171),
    )
    price, variance = model.sample(1000)
    axes[index].plot(model.times, np.sqrt(variance), color=f"C{index}", label=f"hurst = {hurst}")
    axes[index].set_ylabel("Volatility")
    axes[index].legend()
axes[1].set_xlabel("Years")
plt.show()

# %%
# The mean of the variance is the forward variance, which can be a function
# of time. Here the market expects a calmer second half of the year.


def forward_variance(time: float) -> float:
    """Return the expected variance at a time."""
    return 0.09 if time < 0.5 else 0.04


model = RoughBergomiModel(
    hurst=0.1,
    volvol=1.2,
    correlation=-0.7,
    forward_variance=forward_variance,
    rng=np.random.default_rng(172),
)
paths = model.sample_paths(128, paths=50_000)

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(model.times, paths[:, 1].mean(axis=0), label="mean of 50,000 realizations")
ax.plot(
    model.times,
    [forward_variance(time) for time in model.times],
    linestyle="--",
    color="gray",
    label="forward variance",
)
ax.set_xlabel("Years")
ax.set_ylabel("Variance")
ax.legend()
plt.show()
