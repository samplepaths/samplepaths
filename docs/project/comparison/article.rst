:orphan:

How Close Can Pure Python Get to Rust?
======================================

``samplepaths`` and `stochastic-rs <https://pypi.org/project/stochastic-rs/>`_
do a similar job: both generate random realizations, or paths, of stochastic
processes, such as Brownian motion, interest rate models and models of asset
prices with a changing variance. They are built in opposite ways.
``stochastic-rs`` has a core written in Rust and compiled to machine code.
``samplepaths`` is written in Python, on top of ``numpy`` and ``scipy``, with
no compiled code of its own.

We maintain ``samplepaths`` and measured it against ``stochastic-rs`` to learn
two things: what staying in Python costs, and whether our results are right.
The scripts are in the repository, so that anyone can repeat the comparison.

Speed depends on the shape of the work
--------------------------------------

Python is slow when it handles one number at a time. ``numpy`` is fast,
because each call works on a whole array in compiled code. So the question is
how many numbers each call gets.

The table shows the time of ``samplepaths`` divided by that of
``stochastic-rs`` for six of the 19 processes we timed. Below 1,
``samplepaths`` is faster. The batches use all 14 cores of the machine in
both packages.

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Process
     - 100,000 paths of 64 steps
     - 20,000 paths of 1024 steps
     - One path of 4096 steps
   * - Correlated Brownian motions
     - 0.5
     - 1.0
     - 2.9
   * - Fractional Gaussian noise
     - 0.8
     - 0.9
     - 1.0
   * - Brownian motion
     - 0.9
     - 1.4
     - 2.9
   * - GARCH(1, 1)
     - 1.4
     - 2.0
     - 9.7
   * - Heston model
     - 1.4
     - 3.1
     - 10.7
   * - Cox-Ingersoll-Ross
     - 2.0
     - 7.9
     - 13.7

**Large batches of short paths are about level.** For 16 of the 19 processes
``samplepaths`` takes between 0.5 and 1.4 times as long, and it is faster for
seven. The other three take 1.7 to 2.0 times as long. A model which must advance
step by step can advance all its paths together, so each call has plenty to do.

**Long paths favor Rust for some processes.** Those which can be written as
array operations over time stay between 0.8 and 1.4. Those which advance step
by step take 1.6 to 7.9 times as long.

**For a single path, compiled code wins.** Fractional Gaussian noise is level,
but the models which compute one value after another in Python are about 4 to
14 times slower. A path of 4096 values still takes about a millisecond or
less. Small batches also favor Rust: for 1000 paths of 256 steps,
``samplepaths`` is 1.4 to 6.8 times slower.

An example
----------

The Cox-Ingersoll-Ross process, a model of interest rates, is our worst case
in every column. This is the batch of the first column:

.. code-block:: python

    from samplepaths import CoxIngersollRossProcess

    cir = CoxIngersollRossProcess(speed=1.0, mean=1.0, vol=0.3)
    paths = cir.sample_paths(64, paths=100_000, workers=14)

It takes 20.3 milliseconds, against 9.9 for ``stochastic-rs``. Both
approximate the process with small steps. If only the final value matters,
its distribution is known and can be drawn directly, in one step:

.. code-block:: python

    final = cir.sample_paths_exact(1, paths=100_000, initial=1.0)[:, -1]

That takes 1.6 milliseconds and has no error from the size of the steps. This
is not a win over Rust, as the two calls do different work, but the choice of
algorithm can matter more than the language.

Are the results the same?
-------------------------

The packages use different random number generators, so the same seed gives
different paths. What must agree is their distribution.

We compared 45 quantities, such as the final value of a process, with a
Kolmogorov-Smirnov test, which asks whether two samples could come from the
same distribution. For most, each package generated 40,000 paths. The test
finds no difference in 42. The other three have p-values between 0.03 and
0.05, and about two below 0.05 are expected by chance among 45 tests. Repeated
runs move the low values to other processes. The lowest we saw in any run was
0.0003, for the SABR model; with two million paths from each package it became
0.71. We conclude that the packages agree for the processes compared.

It took corrections to get there, on both sides:

* **Two processes of samplepaths were wrong.** The spread of the variance
  gamma process depended on the number of steps, and a process with constant
  elasticity of variance had the wrong drift. Both errors came from the
  package which ``samplepaths`` was forked from, and both are fixed.
* **One model of stochastic-rs was wrong.** In version 2.6.2, the rough
  Bergomi model leaves out a constant factor, so the logarithm of its variance
  spreads too little: a standard deviation of 0.67 instead of 1.5 in our test.
  Version 3.0.0rc5 has it right, and agrees with ours.

Not every disagreement was an error. The packages often define parameters
differently, and one difference was a drift which ``stochastic-rs`` adjusts
itself.

Which one to use
----------------

Choose ``stochastic-rs`` if you need the fastest single path, long paths of
step-by-step models, its additional models, or its tools for option pricing
and calibration, which ``samplepaths`` does not have.

Choose ``samplepaths`` if you work with large batches, want to install nothing
beyond ``numpy`` and ``scipy``, want to read the algorithm in Python, or need
a seed to give the same paths again.

Limits of the comparison
------------------------

The times are from one machine, an Apple M4 Pro, for version 0.6.0 of
``samplepaths`` and version 2.6.2 of ``stochastic-rs``. Others will
give other numbers. The tests of agreement compare one number per path, not
everything about it.

All times are in :doc:`speed`, and all tests of agreement in
:doc:`agreement`.
