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
identical bit for bit to those of version 0.6.0.

Added
~~~~~

* **Sampling at chosen times for all models with several components.**
  ``sample_at()`` and ``sample_at_with_initial()`` work for
  :py:class:`~samplepaths.multivariate.SABRModel` and
  :py:class:`~samplepaths.multivariate.HullWhiteTwoFactorModel`, which used
  to raise ``NotImplementedError``. The Hull-White model draws both
  components from their exact distribution, and needs a drift which is a
  number.

Documentation
~~~~~~~~~~~~~

* Long pages are split: the tables of sampling times are in
  :doc:`/guide/performance/timings`, the jump and Poisson processes in
  :doc:`/guide/continuous/jumps`, the comparison with ``stochastic-rs`` in
  :doc:`/project/comparison/speed` and :doc:`/project/comparison/agreement`, and this changelog
  has one page per minor version.
* The package has a new logo.

Project
~~~~~~~

* A security policy, ``SECURITY.md``, says which versions get fixes and how
  to report a vulnerability privately.
* The tests on macOS are a workflow of their own, as GitHub often has no
  macOS runner for them.
* A failed daily run of the tests opens an issue.

Versions
--------

.. toctree::
   :maxdepth: 1

   changelog/0.6
   changelog/0.5
   changelog/0.4
   changelog/0.3
   changelog/0.2
   changelog/0.1
