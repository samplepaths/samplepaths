"""
Bilateral gamma process
=======================

The difference of two gamma processes: jumps up and jumps down, each with an
intensity and a rate of their own. Here the jumps down are rarer and larger.
"""

import matplotlib.pyplot as plt
import numpy as np

from samplepaths import BilateralGammaProcess

process = BilateralGammaProcess(
    shape_up=20.0,
    rate_up=10.0,
    shape_down=4.0,
    rate_down=2.0,
    t=2.0,
    rng=np.random.default_rng(110),
)

fig, ax = plt.subplots(figsize=(8, 4))
for _ in range(5):
    path = process.sample(1000)
    ax.plot(process.times, path, linewidth=0.9)
ax.set_xlabel("Time")
plt.show()
