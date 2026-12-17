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
identical bit for bit to those of version 0.7.0.

Added
~~~~~

* **Rough volatility models.**
  :py:class:`~samplepaths.multivariate.RoughBergomiModel` and
  :py:class:`~samplepaths.multivariate.RoughHestonModel` describe a price
  whose variance is rougher than a Brownian motion. The first can also be
  sampled at times of your choice. See :doc:`/guide/multivariate/rough`.

Versions
--------

.. toctree::
   :maxdepth: 1

   changelog/0.7
   changelog/0.6
   changelog/0.5
   changelog/0.4
   changelog/0.3
   changelog/0.2
   changelog/0.1
