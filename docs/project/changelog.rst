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
identical bit for bit to those of version 0.8.0.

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
