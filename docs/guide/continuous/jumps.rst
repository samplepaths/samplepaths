Jump and Poisson Processes
==========================

The processes of :py:mod:`samplepaths.continuous` which move by jumps, or
count arrivals. The other continuous-time processes are described in
:doc:`/guide/continuous`.

Jump processes
--------------

.. image:: /_static/gamma_process.png
    :scale: 50%

These processes move by jumps instead of continuous paths.

A :py:class:`~samplepaths.continuous.GammaProcess` is nondecreasing with
gamma distributed increments. Specify it either by the ``mean`` and
``variance`` of its increase per unit time, or by the ``rate`` and ``scale``
of its jumps. The other pair is derived.

.. code-block:: python

    from samplepaths import GammaProcess

    gp = GammaProcess(mean=1, variance=2)
    print(gp.rate, gp.scale)
    # 0.5 0.5

    path = gp.sample(512)

A :py:class:`~samplepaths.continuous.VarianceGammaProcess` is a Brownian
motion with drift evaluated at a random time given by a gamma process, and a
:py:class:`~samplepaths.continuous.CauchyProcess` is a Brownian motion
evaluated at a random time given by a Lévy process. An
:py:class:`~samplepaths.continuous.InverseGaussianProcess` is nondecreasing
with inverse Gaussian increments; its ``mean`` is an increasing function of
time.

.. code-block:: python

    from samplepaths import InverseGaussianProcess
    from samplepaths import VarianceGammaProcess

    vg = VarianceGammaProcess(drift=0, variance=1, scale=1, t=1)
    path = vg.sample(512)

    ig = InverseGaussianProcess(mean=lambda t: 2 * t, scale=1, t=1)
    path = ig.sample(512)

A :py:class:`~samplepaths.continuous.NormalInverseGaussianProcess` is, like
the variance gamma process, a Brownian motion with drift on a random clock,
here an inverse Gaussian process. ``alpha`` sets how heavy its tails are and
``beta`` its asymmetry.

.. code-block:: python

    from samplepaths import NormalInverseGaussianProcess

    nig = NormalInverseGaussianProcess(alpha=2.0, beta=-0.5, delta=1.0, t=1)
    path = nig.sample(512)

A :py:class:`~samplepaths.continuous.BilateralGammaProcess` is the difference
of two gamma processes, which gives the jumps up and the jumps down an
intensity and a rate of their own.

A :py:class:`~samplepaths.continuous.CGMYProcess` adds a parameter,
``stability``, for the small jumps: from many of them to infinitely many whose
sizes no longer add up to a finite number, above 1. ``tempering_down`` and
``tempering_up`` set how fast large jumps get rare. A
:py:class:`~samplepaths.continuous.TemperedStableSubordinator` has the jumps up
only, with a stability below 1, and serves as a random clock.

.. code-block:: python

    from samplepaths import BilateralGammaProcess, CGMYProcess

    gammas = BilateralGammaProcess(shape_up=2, rate_up=10, shape_down=1, rate_down=5)
    path = gammas.sample(512)

    cgmy = CGMYProcess(intensity=0.1, tempering_down=5, tempering_up=10, stability=1.4)
    path = cgmy.sample(512)

Their increments are drawn from the exact distribution over a step of any
length. The CGMY process draws them by rejection, in more parts the longer the
step, so its time depends on the parameters: it grows with the variance of the
process and with the square of the tempering when the stability is near 2.

Compound Poisson process
~~~~~~~~~~~~~~~~~~~~~~~~

A :py:class:`~samplepaths.continuous.CompoundPoissonProcess` is constant
between the jumps of a Poisson process with the given ``rate`` and moves by a
random amount at each jump. The amounts are drawn by a function which takes a
generator and the number of jumps; the default draws from the standard normal
distribution.

.. code-block:: python

    from samplepaths import CompoundPoissonProcess

    # claims of an insurer: 5 per year on average, with exponential sizes
    claims = CompoundPoissonProcess(
        rate=5.0,
        jumps=lambda rng, size: rng.exponential(1000.0, size),
        t=10,
    )
    total = claims.sample(1000)

Draw from the generator the function is given, not from another one. This
keeps the realizations reproducible, also on several threads.

Jump diffusions
~~~~~~~~~~~~~~~

A jump diffusion is a geometric Brownian motion whose value is multiplied by
a random factor at the jumps of a Poisson process. It models a price which
moves continuously most of the time and occasionally gaps.

* :py:class:`~samplepaths.continuous.MertonJumpDiffusion` has jumps with a
  normal distribution in the logarithm, with mean ``jump_mean`` and standard
  deviation ``jump_volatility``.
* :py:class:`~samplepaths.continuous.KouJumpDiffusion` has upward jumps, with
  probability ``up_probability``, and downward jumps, with exponential sizes
  of rates ``up_rate`` and ``down_rate``. Different rates give the asymmetry
  seen in returns.

In both, ``drift`` is the expected rate of return including the jumps: the
expected value at time ``t`` is ``initial * exp(drift * t)``.

.. code-block:: python

    from samplepaths import KouJumpDiffusion
    from samplepaths import MertonJumpDiffusion

    merton = MertonJumpDiffusion(
        drift=0.05, volatility=0.2, rate=1.0, jump_mean=-0.1, jump_volatility=0.15
    )
    prices = merton.sample_with_initial(252, initial=100.0)

    kou = KouJumpDiffusion(
        drift=0.05, volatility=0.2, rate=1.0, up_probability=0.3, up_rate=20.0, down_rate=10.0
    )
    prices = kou.sample_paths_with_initial(252, paths=10_000, initial=100.0)

Poisson processes
-----------------

.. image:: /_static/poisson_process.png
    :scale: 50%

The Poisson processes are different from the other continuous-time
processes: a realization is the sequence of arrival times, not the value of
the process on a time grid. They have no parameter ``t``.

``sample(n)`` generates the times of ``n`` arrivals, preceded by zero.
``sample_with_length(length)`` generates the arrivals over a length of time
instead; its last value is the first arrival after ``length``.

.. code-block:: python

    from samplepaths import PoissonProcess

    pp = PoissonProcess(rate=2.0)

    times = pp.sample(100)  # 101 values, starting at zero
    times = pp.sample_with_length(10.0)

A :py:class:`~samplepaths.continuous.HawkesProcess` is self-exciting: every
arrival raises the rate of the following arrivals by ``excitation``, and the
effect fades at the rate ``decay``. Its arrivals come in clusters, as
earthquakes and their aftershocks or trades in a market do. Without
excitation it is a Poisson process with the rate ``baseline``.

.. code-block:: python

    from samplepaths import HawkesProcess

    hawkes = HawkesProcess(baseline=1.0, excitation=1.5, decay=2.0)

    times = hawkes.sample(100)  # 101 values, starting at zero
    times = hawkes.sample_with_length(10.0)

``excitation`` must be smaller than ``decay``, so that an arrival triggers
less than one further arrival on average and the process settles to the rate
``baseline / (1 - excitation / decay)``.

In a :py:class:`~samplepaths.continuous.MixedPoissonProcess` the rate is
random. A new rate is drawn from ``rate_func`` for each realization, and is
available as the ``rate`` attribute afterwards.

.. code-block:: python

    import numpy as np
    from samplepaths import MixedPoissonProcess

    rng = np.random.default_rng(3)
    mpp = MixedPoissonProcess(rate_func=rng.uniform, rate_args=(1, 5), rng=rng)

    times = mpp.sample(100)
    print(mpp.rate)  # the rate used for this realization
