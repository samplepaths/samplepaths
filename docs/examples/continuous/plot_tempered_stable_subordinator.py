"""
Tempered stable subordinator
============================

An increasing process which moves by jumps only, many small and few large. It
serves as a random clock for other processes.
"""

import matplotlib.pyplot as plt
import numpy as np

from samplepaths import TemperedStableSubordinator

process = TemperedStableSubordinator(
    intensity=1.0, tempering=2.0, stability=0.6, t=2.0, rng=np.random.default_rng(112)
)

fig, ax = plt.subplots(figsize=(8, 4))
for _ in range(5):
    path = process.sample(1000)
    ax.plot(process.times, path, linewidth=0.9)
ax.set_xlabel("Time")
plt.show()
