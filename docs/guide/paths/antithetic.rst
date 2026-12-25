Antithetic pairs
================

The error of an estimate falls with the square root of the number of
realizations. For many quantities, pairs of opposite realizations reduce it
without generating more of them. With ``antithetic=True``, the second half of the
realizations uses the normal random numbers of the first half with the
opposite sign, so that row ``i`` and row ``i + paths // 2`` are a pair:

.. code-block:: python

    import numpy as np
    from samplepaths import GeometricBrownianMotion

    rate, volatility, spot, strike = 0.05, 0.2, 100.0, 105.0
    paths = 200_000

    gbm = GeometricBrownianMotion(
        drift=rate, volatility=volatility, rng=np.random.default_rng(1)
    )
    prices = spot * gbm.sample_paths(64, paths, antithetic=True)[:, -1]
    payoffs = np.exp(-rate) * np.maximum(prices - strike, 0.0)

    # The two rows of a pair depend on each other: average them first.
    pairs = (payoffs[: paths // 2] + payoffs[paths // 2 :]) / 2
    error = pairs.std() / np.sqrt(len(pairs))

    print(round(pairs.mean(), 2), round(error, 3))
    # 8.02 0.023

Every row has the distribution of the process, so estimates stay unbiased.
How much is gained depends on the quantity. Compared with 200,000 independent
realizations of the same process:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Estimate
     - Error, independent
     - Error, antithetic
     - Variance divided by
   * - Mean of the final price
     - 0.047
     - 0.009
     - 25
   * - Price of the call option
     - 0.029
     - 0.023
     - 1.6
   * - Mean distance of the final price from its mean
     - 0.029
     - 0.040
     - 0.5

The last row is a warning: a quantity which is large for both rows of a pair,
such as a distance or a square, is estimated *worse*. Use antithetic pairs for
quantities which rise or fall with the path.

* **The number of realizations must be even.** ``workers`` can be used as
  usual; the order of the rows is the same.
* **Only processes driven by normal random numbers are supported.** These are
  the Brownian motions, the noises, the time series and the diffusion
  processes, and the SABR, the rough volatility and the two-factor
  Hull-White models. Others raise
  ``NotImplementedError``: the processes with jumps or gamma increments, those
  with discrete states, and the Heston and the two-factor Cox-Ingersoll-Ross
  models, whose variance or factors are drawn from their exact distribution.
* **The Bessel processes and the Brownian excursion raise the error too.**
  Their realizations do not change with the sign of the random numbers, so
  the second half would only repeat the first.
