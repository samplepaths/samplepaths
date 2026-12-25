Migrating from stochastic
=========================

``samplepaths`` is a fork of
`stochastic <https://github.com/crflynn/stochastic>`_ version 0.7.0, written
by Christopher Flynn. The fork keeps the original processes and algorithms
and is developed independently of the original package. See :doc:`about`
for what the fork adds and why.

Changes from stochastic 0.7.0
-----------------------------

Code written for ``stochastic`` needs the following changes to run on
``samplepaths``.

* The import name is ``samplepaths`` instead of ``stochastic``, and the
  ``processes`` level of the package was removed:

  .. code-block:: python

      # stochastic
      from stochastic.processes.continuous import BrownianMotion

      # samplepaths
      from samplepaths.continuous import BrownianMotion
      from samplepaths import BrownianMotion  # also possible

* Python 3.11 or newer is required, together with ``numpy`` 2.2 and
  ``scipy`` 1.15 or newer.
* Only :py:class:`numpy.random.Generator` is supported for random number
  generation. Support for the legacy ``numpy.random.RandomState`` and the
  ``use_randomstate()`` function were removed.
* :py:func:`samplepaths.random.seed` and
  :py:func:`samplepaths.random.use_generator` take keyword arguments only,
  for example ``random.seed(value=42)``.
* The continuous-time, diffusion and noise process classes take keyword
  arguments only, for example ``BrownianMotion(drift=1, scale=1, t=1)``.
* The ``algorithm`` argument of ``sample()`` was replaced by one method per
  algorithm: ``sample_davies_harte()`` and ``sample_hosking()``.
* Optional arguments of ``sample()`` moved to dedicated methods, so that
  ``sample(n)`` has the same signature on every process:

  * ``sample_with_initial()`` and ``sample_at_with_initial()`` on
    :py:class:`~samplepaths.continuous.GeometricBrownianMotion`,
    and ``sample_with_initial()`` on the diffusion processes
  * ``sample_with_length()`` on
    :py:class:`~samplepaths.continuous.PoissonProcess` and
    :py:class:`~samplepaths.continuous.MixedPoissonProcess`
  * ``sample_with_endpoint()`` and ``sample_at_with_endpoint()`` on
    :py:class:`~samplepaths.continuous.BrownianMeander`
  * ``sample_with_start()`` on
    :py:class:`~samplepaths.discrete.MoranProcess`

* The ``times(n)`` method was replaced by the ``times`` attribute, which
  holds the time values of the most recent realization.
* The processes which cannot be sampled at specified times either have no
  ``sample_at()`` or raise ``NotImplementedError``.
* The package ships type hints (``py.typed``).

Behavior fixes
--------------

The following results differ from ``stochastic`` 0.7.0 because of corrected
defects:

* The drift of :py:class:`~samplepaths.continuous.BrownianMotion` realizations
  generated with ``sample()`` is proportional to time for every ``t``.
  Previously the drift term was only correct for ``t = 1``.
* :py:class:`~samplepaths.continuous.GeometricBrownianMotion` realizations
  follow :math:`S_0 \exp((\mu - \sigma^2 / 2) t + \sigma W_t)` for every
  ``t``.
* ``sample_partition()`` of
  :py:class:`~samplepaths.discrete.ChineseRestaurantProcess` numbers the
  first customer 0 instead of 1, consistently with the other customers.
* ``sample_davies_harte()`` and ``sample_hosking()`` of
  :py:class:`~samplepaths.continuous.FractionalBrownianMotion` return the
  motion, like ``sample()``, instead of its increments.
* The parameter ``t`` of the colored noises scales the realization, which
  has a variance close to ``t / n``. It used to have no effect.
* A volatility exponent of a diffusion process given as a function is called
  with the time instead of the value of the process.
* The processes built on Brownian motion, such as the Wiener and the Bessel
  processes, no longer carry the ``drift`` and ``scale`` attributes of
  :py:class:`~samplepaths.continuous.BrownianMotion`, which changed their
  realizations when set.
* :py:class:`~samplepaths.continuous.InverseGaussianProcess` follows a
  change of its ``mean`` function on an instance. Its increments have the
  inverse Gaussian distribution it documents and are positive; they used to
  have too small a variance and could be negative. ``sample_at()`` returns one
  value per time also when the first time is not zero.
* ``BrownianExcursion.sample_at()`` has the distribution of the excursion at
  any times. It used to be wrong for times which are not equally spaced, and
  too low for a few equally spaced ones.
* ``CauchyProcess.sample_at()`` no longer fails when its random time change
  makes a very large jump.
* :py:class:`~samplepaths.continuous.VarianceGammaProcess` has the spread of
  the process it documents, :math:`(\sigma^2 + \theta^2 \nu) t` in
  variance. It used to be too small and to depend on the number of
  increments.
* :py:class:`~samplepaths.diffusion.ConstantElasticityVarianceProcess` has the
  drift :math:`\mu X_t` it documents, instead of :math:`\mu (X_t - 1)`.

See the :doc:`changelog` for the version in which each fix was made.
