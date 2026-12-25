Changelog
=========

All notable changes to ``samplepaths``, most recent first, with one page per
minor version. Times were measured as described in
:doc:`/guide/performance`.

Changes which are merged and not released yet are listed here, under a
heading "Unreleased". At a release they move to the page of their version.

Unreleased
----------

Realizations of ``sample()`` and ``sample_at()`` for a given seed are
identical bit for bit to those of version 0.8.0, except for the inverse
Gaussian process, the colored noises and ``sample_at()`` of the Brownian
excursion, which were wrong. See "Fixed" below.

Added
~~~~~

* **Processes with jumps.**
  :py:class:`~samplepaths.continuous.BilateralGammaProcess`,
  :py:class:`~samplepaths.continuous.CGMYProcess` and
  :py:class:`~samplepaths.continuous.TemperedStableSubordinator`. See
  :doc:`/guide/continuous/jumps`.
* **Volatility models with two factors.**
  :py:class:`~samplepaths.multivariate.DoubleHestonModel` and
  :py:class:`~samplepaths.multivariate.TwoFactorBergomiModel`. See
  :doc:`/guide/multivariate`.
* **Correlated fractional Brownian motions.**
  :py:class:`~samplepaths.multivariate.CorrelatedFractionalBrownianMotions`.
  See :doc:`/guide/multivariate/correlated`.
* **Exact sampling of the Heston price.** ``sample_exact()`` and
  ``sample_paths_exact()`` have no error from the size of the steps. See
  :doc:`/guide/exact`.
* **Antithetic sampling.** ``sample_paths()`` takes ``antithetic=True``, which
  generates the second half of the realizations from the normal random numbers
  of the first half with the opposite sign. This reduces the error of many
  Monte Carlo estimates. Processes which use other random numbers, or do not
  change with the sign, raise ``NotImplementedError``. See
  :doc:`/guide/paths/antithetic`.

Changed
~~~~~~~

* **Faster single realizations of the diffusion processes** with constant
  parameters. ``sample(4096)`` takes about 40% less time for a volatility
  exponent other than 0 and 1, as in the Cox-Ingersoll-Ross and the CEV
  process, and about 10% less for the others, such as the Vasicek process.

Fixed
~~~~~

* :py:class:`~samplepaths.continuous.InverseGaussianProcess` had about half the
  variance it should have, a wrong mean with few steps, and could decrease.
  Every realization changes. Its ``sample_at()`` also lost the last value when
  the first time was not zero, and accepted times which decrease.
* ``sample_at()`` of :py:class:`~samplepaths.continuous.BrownianExcursion` was
  wrong, most of all for unequal steps. It is now exact at any times, and its
  realizations change. ``sample()`` is the same as before.
* The colored noises, such as :py:class:`~samplepaths.noise.WhiteNoise` and
  :py:class:`~samplepaths.noise.PinkNoise`, had half the power they should
  have at the highest frequency when the number of increments is even, and too
  high a variance with few increments: 1.0 instead of 0.5 for two. The
  variance of a realization is now ``t / n``. Every realization changes, by
  little when there are many increments.
* :py:class:`~samplepaths.continuous.GammaProcess` ignored a ``rate`` or ``scale``
  set after it was made. The documentation called ``scale`` the size of the
  jumps; it is its inverse.
* The random walk takes a NumPy array of steps, and new ``weights`` have an
  effect. The Markov chain rejects negative probabilities and follows a new
  transition matrix. The Chinese restaurant process accepts every valid
  negative discount. The Dirichlet process draws from its current generator.
* The exponential GARCH model with several ``beta`` accepted some coefficients
  for which its variance grows without bound, and rejected some for which it
  does not.
* Parameters and times which are infinite or not a number raise
  ``ValueError``. Most were accepted, and the realizations were then not a
  number either.
* A rate of zero for the Poisson process, weights which are all zero and
  a number of steps of zero raise ``ValueError`` instead of
  ``ZeroDivisionError``. ``BrownianMeander.sample_at()`` accepts a list, and
  ``sample_at([0])`` works for the Brownian bridge, the Brownian meander and
  the two-factor Hull-White model.
* The correlation matrix of the correlated motions is read-only. A changed
  element had no effect on the realizations.
* ``VarianceGammaProcess.sample_at()`` rejects times which are not strictly
  increasing.

Documentation
~~~~~~~~~~~~~

* An :doc:`article </project/comparison/article>` on how ``samplepaths``
  compares with ``stochastic-rs``, for readers who know neither package.

Versions
--------

.. toctree::
   :maxdepth: 1

   changelog/0.8
   changelog/0.7
   changelog/0.6
   changelog/0.5
   changelog/0.4
   changelog/0.3
   changelog/0.2
   changelog/0.1
