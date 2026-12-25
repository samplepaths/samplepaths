Correlated Motions
==================

Several motions with a given correlation, one per row of a realization.

Correlated Brownian motions
---------------------------

.. image:: /_static/correlated_brownian_motions.png
    :scale: 50%

:py:class:`~samplepaths.multivariate.CorrelatedBrownianMotions` are standard
Brownian motions whose increments over the same time step are correlated.
Give one number for two motions, or a correlation matrix for more.

.. code-block:: python

    from samplepaths import CorrelatedBrownianMotions

    two = CorrelatedBrownianMotions(correlation=0.8)
    first, second = two.sample(1000)

    three = CorrelatedBrownianMotions(
        correlation=[[1.0, 0.5, 0.2], [0.5, 1.0, -0.3], [0.2, -0.3, 1.0]], t=2
    )
    motions = three.sample(1000)  # shape (3, 1001)

They are the building block of models with several sources of randomness.
Correlated geometric Brownian motions, for a basket of assets, are their
exponentials:

.. code-block:: python

    import numpy as np

    motions = two.sample_paths(252, paths=10_000)
    volatility = np.array([[0.2], [0.3]])
    prices = 100 * np.exp(-volatility**2 / 2 * two.times + volatility * motions)

Correlated fractional Brownian motions
--------------------------------------

.. image:: /_static/correlated_fractional_brownian_motions.png
    :scale: 50%

:py:class:`~samplepaths.multivariate.CorrelatedFractionalBrownianMotions`
are the same for the
:py:class:`~samplepaths.continuous.FractionalBrownianMotion`. All motions
have the Hurst parameter ``hurst``, and the correlation is that of their
values at any one time and of their increments over any one step:

.. math::

    \operatorname{cov}(B^i_s, B^j_t)
    = \frac{\rho_{ij}}{2} \left(s^{2H} + t^{2H} - |t - s|^{2H}\right)

.. code-block:: python

    from samplepaths import CorrelatedFractionalBrownianMotions

    rough = CorrelatedFractionalBrownianMotions(hurst=0.2, correlation=0.8)
    first, second = rough.sample(1000)
    first, second = rough.sample_at([0, 0.1, 0.5, 2])

Both methods are exact. The time of ``sample_at()`` grows with the cube of
the number of times, so prefer ``sample()`` for a long realization with equal
steps.
