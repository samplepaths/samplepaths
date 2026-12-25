Roadmap
=======

The work which is open, most useful first within each part. This page is
the list of record: when an item is done, remove it and add the change to
the :doc:`changelog`; when new work is found or put off, add it here.

Sampling
--------

* **Measure** ``sample_at()`` **of the processes with several components.**
  Their column in :doc:`/guide/performance/timings` is empty, although all
  of them support it since it was measured. Measure the whole table again on
  an idle machine, so that its numbers stay comparable.
* **Measure the rough volatility models** on the same occasion. They are
  missing from :doc:`/guide/performance/timings`.
* **Measure single realizations of the diffusion processes** as well, for the
  same table and for :doc:`comparison/speed`. Those with a fractional
  exponent, such as the Cox-Ingersoll-Ross process, became faster after both
  were measured.
* **Quasi-random and antithetic sampling.** For Monte Carlo estimates,
  reducing the variance gives more accuracy per realization than more speed.
  It needs a decision on the interface first: an argument of
  ``sample_paths()``, or a generator which the process accepts.
* **Exact methods for more processes.** The Heston price could use the exact
  scheme of Broadie and Kaya where accuracy matters more than time.

Models
------

Models which ``stochastic-rs`` has and ``samplepaths`` does not, to add when
someone asks for them:

* further jump and Lévy processes: CGMY, tempered stable, bilateral gamma
* multi-factor volatility models, and correlated fractional processes

Not planned: term-structure models (HJM, LMM), option pricing, calibration
and statistical tests. See :doc:`decisions`.

Project
-------

* **Enable the version updates of Dependabot.** They are off, as in every
  fork, so ``dependabot.yml`` does nothing. They are enabled in the settings
  of the repository.
* **A write-up of the comparison with stochastic-rs**, for readers who do
  not know the package: pure Python, level with compiled code on large
  batches, and checked against it.
