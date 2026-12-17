"""
Rough Heston model
==================

The Heston model with a rough variance, which still reverts to a mean. A
Hurst parameter of 0.5 gives the Heston model back.
"""

import matplotlib.pyplot as plt
import numpy as np

from samplepaths import RoughHestonModel

model = RoughHestonModel(
    hurst=0.1,
    speed=0.5,
    mean=0.04,
    vol=0.15,
    correlation=-0.7,
    rng=np.random.default_rng(173),
)
price, variance = model.sample_with_initial(1000, initial=100.0)

fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
axes[0].plot(model.times, price)
axes[0].set_ylabel("Price")
axes[1].plot(model.times, variance, color="C1")
axes[1].set_ylabel("Variance")
axes[1].set_xlabel("Years")
plt.show()

# %%
# The distribution of the return over one week, for a rough variance and for
# that of the Heston model. Over so short a time the rough variance has
# already moved far from its start, which gives the return a longer tail on
# the left.

fig, ax = plt.subplots(figsize=(8, 3.5))
for hurst in (0.5, 0.1):
    model = RoughHestonModel(
        hurst=hurst,
        speed=0.5,
        mean=0.04,
        vol=0.3,
        correlation=-0.7,
        t=1 / 52,
        rng=np.random.default_rng(174),
    )
    final = model.sample_paths(32, paths=100_000)[:, 0, -1]
    ax.hist(
        np.log(final),
        bins=np.linspace(-0.15, 0.1, 126),
        density=True,
        histtype="step",
        label=f"hurst = {hurst}",
    )
ax.set_yscale("log")
ax.set_xlabel("Logarithm of the return after one week")
ax.legend()
plt.show()
