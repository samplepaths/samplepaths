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
* **Measure the processes added since version 0.8** on the same occasion, the
  rough volatility models included. They are missing from :doc:`/guide/performance/timings`.
* **Measure single realizations of the diffusion processes** as well, for the
  same table and for :doc:`comparison/speed`. Those with a fractional
  exponent, such as the Cox-Ingersoll-Ross process, became faster after both
  were measured.
* **Antithetic sampling with a chosen initial value.**
  ``sample_paths_with_initial()`` does not take ``antithetic`` yet.
* **Quasi-random sampling.** Each process would have to say which random
  numbers belong to a realization; see :doc:`decisions`.

Models
------

Models which ``stochastic-rs`` has and ``samplepaths`` does not, to add when
someone asks for them:

* further jump processes and further volatility models

Not planned: term-structure models (HJM, LMM), option pricing, calibration
and statistical tests. See :doc:`decisions`.

Project
-------

* **Enable the version updates of Dependabot.** They are off, as in every
  fork, so ``dependabot.yml`` does nothing. They are enabled in the settings
  of the repository.
