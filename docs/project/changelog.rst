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

Changed
~~~~~~~

* **Faster single realizations of the diffusion processes** with constant
  parameters. ``sample(4096)`` takes about 40% less time for a volatility
  exponent other than 0 and 1, as in the Cox-Ingersoll-Ross and the CEV
  process, and about 10% less for the others, such as the Vasicek process.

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
