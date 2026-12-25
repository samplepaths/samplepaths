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

Known defects
-------------

* **The highest frequency of the colored noises is too weak** when the number
  of increments is even: it has half the power it should. The variance is
  also too high with few increments, 1.0 instead of 0.5 for two. A fix changes
  the seeded results of all of them.
* **An initial value outside the domain is moved into it** without an error
  by the bounded diffusions, such as the Kimura and the Gompertz process.
* **The drift of the constant elasticity of variance process** cannot be a
  function of time, although its other parameters can.
* **The representations are not always useful.** The diffusion processes show
  the address of a function, and the named colored noises the name of their
  base class.

* **The Brownian excursion of** ``sample()`` **is too low with few steps**, by
  about 8% halfway with 100 of them. ``sample_at()`` is exact; a
  ``sample_exact()`` could use the same method.
* **A negative volatility is accepted** by the diffusion processes, although
  not by the Brownian motions.
* **The discrete processes accept positional parameters**, against the rule
  that they are keyword-only.
* **The scale of the Cauchy process** is :math:`t / \sqrt{2}` instead of
  :math:`t`. Its documentation should say so.

Tests
-----

* **Compare more processes with theory.** The tests of about 20 classes, such
  as the gamma, the Poisson and the Cauchy process, the Markov chain and the
  random walk, check only shapes and seeded values, which would not show a
  wrong mean or variance. This is how the errors of the inverse Gaussian
  process remained unnoticed.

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
* **Pin the actions of the workflows to commits** instead of tags, above all
  in the one which publishes to PyPI. Dependabot can then update them.
