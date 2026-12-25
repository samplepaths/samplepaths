"""
Double Heston model
===================

A price whose variance is the sum of a fast variance and a slow one.
"""

import matplotlib.pyplot as plt
import numpy as np

from samplepaths import DoubleHestonModel

model = DoubleHestonModel(
    speed=(8.0, 0.5),
    mean=(0.02, 0.02),
    vol=(0.5, 0.12),
    correlation=(-0.9, -0.2),
    t=3,
    rng=np.random.default_rng(181),
)
price, fast, slow = model.sample(1500)

fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
axes[0].plot(model.times, price)
axes[0].set_ylabel("Price")
axes[1].plot(model.times, fast, color="C1", linewidth=0.8, label="fast variance")
axes[1].plot(model.times, slow, color="C2", label="slow variance")
axes[1].set_xlabel("Years")
axes[1].set_ylabel("Variance")
axes[1].legend()
plt.show()

# %%
# The variances have different correlations with the price, so the skew of
# the returns depends on which one is the larger. Both models below start from
# the same total variance.

fig, ax = plt.subplots(figsize=(8, 3.5))
for label, initial_variance in (
    ("mostly fast variance", (0.05, 0.01)),
    ("mostly slow variance", (0.01, 0.05)),
):
    model = DoubleHestonModel(
        speed=(8.0, 0.5),
        mean=(0.02, 0.02),
        vol=(1.0, 0.12),
        correlation=(-0.9, 0.0),
        initial_variance=initial_variance,
        t=0.1,
        rng=np.random.default_rng(182),
    )
    returns = np.log(model.sample_paths(32, paths=50_000)[:, 0, -1])
    standardized = (returns - returns.mean()) / returns.std()
    ax.hist(standardized, bins=100, range=(-5, 4), density=True, histtype="step", label=label)
ax.set_xlabel("Return over 0.1 years, in standard deviations")
ax.set_ylabel("Density")
ax.legend()
plt.show()
