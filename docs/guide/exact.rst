Exact Sampling
==============

The Euler-Maruyama method approximates a diffusion process over each time
step, and the approximation depends on the size of the step. For some
processes the value after a step has a known distribution given the value
before. Drawing from that distribution is exact: the realization does not
depend on the grid, and a single step gives the true distribution of the
final value.

Which processes
---------------

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Process
     - Value after a step, given the value before
   * - :py:class:`~samplepaths.diffusion.VasicekProcess`,
       :py:class:`~samplepaths.diffusion.OrnsteinUhlenbeckProcess` and
       :py:class:`~samplepaths.diffusion.ExtendedVasicekProcess`
     - normal
   * - :py:class:`~samplepaths.diffusion.CoxIngersollRossProcess`
     - a multiple of a noncentral chi-square variate
   * - :py:class:`~samplepaths.multivariate.HestonModel` and
       :py:class:`~samplepaths.multivariate.BatesModel`
     - the variance as above; the price is lognormal given the variance at
       both ends of the step and its integral over the step

The parameters must be numbers, with a positive speed. The factors of the
two-factor Cox-Ingersoll-Ross model are exact in the same way, without a
method of their own.

The methods
-----------

``sample_exact(n, initial)`` and ``sample_paths_exact(n, paths, initial)``
are the exact counterparts of ``sample_with_initial()`` and
``sample_paths_with_initial()``. ``sample()`` and ``sample_paths()`` keep
using the Euler-Maruyama method, or that of Andersen for the Heston and Bates
models, so their results for a given seed do not change.

.. code-block:: python

    from samplepaths import CoxIngersollRossProcess, VasicekProcess

    vasicek = VasicekProcess(speed=1.0, mean=0.03, vol=0.01, t=10)
    path = vasicek.sample_exact(120, initial=0.02)

    cir = CoxIngersollRossProcess(speed=1.0, mean=0.04, vol=0.6)
    final = cir.sample_paths_exact(1, paths=100_000, initial=0.04)[:, -1]

Compared with the Euler-Maruyama method:

* **One step is enough for the final value.** 100,000 exact final values
  take 0.8 milliseconds for a Vasicek process and 1.6 for a
  Cox-Ingersoll-Ross process.
* **A Cox-Ingersoll-Ross process is never negative.** When
  ``2 * speed * mean`` is less than ``vol ** 2`` the process reaches zero.
  The Euler-Maruyama method then steps below zero and returns ``nan``; with
  the parameters above it does so for most realizations. The exact method
  returns zero and carries on.
* **The cost of a step differs by process.** For the Vasicek family the
  exact method is faster: one realization of 4096 increments takes 0.06
  instead of 0.21 milliseconds, because no step is taken in Python. For the
  Cox-Ingersoll-Ross process a step costs about twice as much, 1.1 against
  0.46 milliseconds.

The Heston and Bates models
---------------------------

``sample()`` of these models already draws the variance from its exact
distribution, and approximates the price. ``sample_exact()`` gives the price
its true distribution too, for any number of steps:

.. code-block:: python

    from samplepaths import HestonModel

    heston = HestonModel(speed=0.5, mean=0.04, vol=1.0, correlation=-0.9, t=10)
    final_prices = heston.sample_paths_exact(1, paths=100_000, initial=100.0)[:, 0, -1]

This is the scheme of Broadie and Kaya (2006). The integral of the variance
over a step, given the variance at its two ends, is an infinite sum of gamma
variates (Glasserman and Kim, 2011). At least the first twenty are drawn, and
one gamma variate with the right mean and variance stands for the others.
This is the only approximation, and it is a small one: with the parameters
above, where the variance is next to zero about half of the time, the
distribution of 4 million final prices drawn in one step could not be told
from the true one, computed from the characteristic function.

A step costs many times that of ``sample()``, because it draws more than
forty random numbers instead of two. Use ``sample_exact()`` with the few
times at which the price is needed, and ``sample()`` for a fine grid, where
its approximation is good. The rough Heston model has no exact method, and
its ``sample_exact()`` raises ``NotImplementedError``.

Sampling at chosen times
------------------------

Because the exact methods do not need equal steps, these processes can be
sampled at any increasing times with ``sample_at(times)`` and
``sample_at_with_initial(times, initial)``.

.. code-block:: python

    from samplepaths import CoxIngersollRossProcess

    cir = CoxIngersollRossProcess(speed=1.0, mean=0.04, vol=0.2)
    rates = cir.sample_at_with_initial([0, 0.25, 0.5, 1, 2, 5, 10], initial=0.03)

The same holds for the
:py:class:`~samplepaths.diffusion.HoLeeProcess`, whose noise is exact, and
for these :doc:`processes with several components <multivariate>`, which
return one row per component and one column per time:

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Process
     - At the chosen times
   * - :py:class:`~samplepaths.multivariate.CorrelatedBrownianMotions` and
       :py:class:`~samplepaths.multivariate.CorrelatedFractionalBrownianMotions`
     - exact
   * - :py:class:`~samplepaths.multivariate.TwoFactorCoxIngersollRossModel`
     - exact
   * - :py:class:`~samplepaths.multivariate.HestonModel` and
       :py:class:`~samplepaths.multivariate.BatesModel`
     - the variance is exact; the price is that of ``sample()``, as accurate
       as the longest step is short
   * - :py:class:`~samplepaths.multivariate.DoubleHestonModel`
     - the variances are exact; the price is as accurate as the longest step
       is short
   * - :py:class:`~samplepaths.multivariate.TwoFactorBergomiModel` and
       :py:class:`~samplepaths.multivariate.RoughBergomiModel`
     - the variance is exact; the price is as accurate as the longest step
       is short
   * - :py:class:`~samplepaths.multivariate.SABRModel`
     - the volatility is exact; the forward is as accurate as the longest
       step is short
   * - :py:class:`~samplepaths.multivariate.HullWhiteTwoFactorModel`
     - exact, with a drift which is a number

When the first time is not zero, the realization has no value for time zero
and starts with the value at the first time. A parameter given as a function
of time makes ``sample_exact()`` raise ``ValueError`` and ``sample_at()``
raise ``NotImplementedError``.
