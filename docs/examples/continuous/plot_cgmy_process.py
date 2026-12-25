"""
CGMY process
============

A process which moves by jumps only. ``stability`` sets how it does so: with
a small value a few jumps stand out, and near 2 the path looks like that of a
Brownian motion.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gamma

from samplepaths import CGMYProcess

fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
for index, stability in enumerate((0.2, 0.8, 1.6)):
    # The intensity which gives the value at time 1 a variance of 1.
    intensity = 1 / (2 * gamma(2 - stability) * 3.0 ** (stability - 2))
    process = CGMYProcess(
        intensity=intensity,
        tempering_down=3.0,
        tempering_up=3.0,
        stability=stability,
        rng=np.random.default_rng(111),
    )
    path = process.sample(2000)
    axes[index].plot(process.times, path, color=f"C{index}", label=f"stability = {stability}")
    axes[index].legend()
axes[-1].set_xlabel("Time")
plt.show()
