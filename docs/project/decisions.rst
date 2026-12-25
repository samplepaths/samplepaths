Decisions
=========

Choices which shaped the package, with their reasons, most general first.
Read this page before proposing to change one of them, and add an entry when
a choice is made which someone could later question: what was chosen, what
the alternative was, and why.

The package
-----------

**Pure Python on NumPy and SciPy.**
   No compiled extension of its own. The package installs wherever NumPy
   does, every process is one readable module, and for large batches it is
   level with a Rust implementation; see :doc:`comparison`. The price is a
   single realization of the step-by-step models, 4 to 14 times slower than
   compiled code.

**The name samplepaths.**
   The package is a fork of ``stochastic``. The names ``stochastic`` and
   ``pystochastic`` were taken on PyPI, and the fork needed a name of its
   own to be published.

**Simulation only.**
   No option pricing, calibration, statistical tests or plain probability
   distributions, which ``stochastic-rs`` has. They are other packages'
   work, and each would need its own validation.

**Python 3.11 and newer.**
   Python 3.10 is past its end of life, and its SciPy wheels no longer load
   everywhere.

The interface
-------------

**Results for a given seed never change, except for fixes.**
   ``sample()`` and ``sample_at()`` return the same values, bit for bit, in
   every version. Users rely on a seed to reproduce published results. A fix
   may change results and says so in the changelog.

**A better algorithm is a new method.**
   Exact sampling is ``sample_exact()``, not a change of ``sample()``, which
   keeps the Euler-Maruyama method. This follows from the rule above. The
   Euler-Maruyama method of the Cox-Ingersoll-Ross process still returns
   ``nan`` when a step goes below zero for the same reason.

**sample_paths() has the distribution of sample(), not its numbers.**
   Generating all realizations together draws the random numbers in another
   order. Asking for the same numbers would forbid most of the speed.

**Antithetic sampling is an argument of sample_paths().** *(Proposed.)*
   ``sample_paths(n, paths, antithetic=True)`` runs the process twice from
   the same state of its generator, the second time with the normal numbers
   mirrored. The alternative was a generator given to the process as ``rng``
   which mirrors the second half of the numbers it returns. Such a generator
   only sees the shape of one draw, and processes draw ``(paths, n)``,
   ``(n, paths)`` or one step at a time, so it cannot tell which numbers
   belong to the second half of the realizations. It would also have to know
   how the work is split between threads, and it would change ``sample()``
   without a visible sign.

**Antithetic sampling is refused, never approximated.**
   The mirrored run uses a generator which only gives normal numbers and
   raises an error for any other kind, so a process needs no list of what it
   supports. Repeating the other random numbers unchanged would give the
   right distribution as well, but realizations which are only partly
   antithetic. A process whose realizations do not change with the sign of
   the numbers sets ``_even_in_normals`` and is refused as well, since its
   pairs would be two copies.

**Quasi-random numbers do not fit the mirrored generator.**
   A point of a Sobol sequence belongs to one realization and needs one
   dimension for each normal number of it. The process would have to say how
   many numbers a realization takes and which axis of a draw holds them, which
   none does today. The gain also depends on giving the first dimensions to
   the coarse shape of the path, for example with a Brownian bridge, which is
   another construction of each process. If it is added, it belongs beside
   ``antithetic`` as an argument of ``sample_paths()`` for the few processes
   which support it, not as a generator.

**Several components are one array with a component axis.**
   ``(components, n + 1)`` from ``sample()`` and
   ``(paths, components, n + 1)`` from ``sample_paths()``, with the names in
   ``components``. A tuple of arrays was the alternative; one array unpacks
   the same way, ``price, variance = model.sample(n)``, and keeps
   ``sample_paths()`` a single array like for every other process.

**Parameters of the hidden component are constructor arguments.**
   ``initial_variance`` of the Heston model and ``initial_volatility`` of the
   SABR model belong to the model, while the initial price is an argument of
   ``sample_with_initial()``, as for the other processes.

**Models keep the names they are known by.**
   ``HestonModel``, ``BatesModel``, ``SABRModel``, not ``...Process``: these
   are the names people search for.

The processes
-------------

**The Heston variance is drawn from its exact distribution.**
   The Euler method needs the variance to be cut off at zero and depends on
   the step. The exact noncentral chi-square transition does neither, and
   the price then uses the discretization of Andersen. It costs more per
   step than a normal variate.

**The exact Heston price uses the gamma expansion.**
   ``sample_exact()`` needs the integral of the variance over a step given
   its two ends. Broadie and Kaya invert its characteristic function for
   every draw, with complex Bessel functions whose branch has to be tracked.
   The expansion of Glasserman and Kim needs only Poisson and gamma variates,
   for all realizations and steps at once. Their Bessel variate is not drawn
   either: it is the Poisson number of the mixture from which the variance at
   the end of the step was drawn. Twenty terms are drawn, and more when the
   step is longer than :math:`2 \pi / \kappa`, as the terms then decrease
   later. The rest is one gamma variate with the same mean and variance.

**The double Heston model is the product of two Heston models.**
   Its two variances are independent, each with its own part of the price, so
   the price is the product of two independent prices. It is generated that
   way, which leaves one implementation of the scheme to maintain.

**The factors of the two-factor Bergomi model are normalized.**
   The weights are :math:`1 - \theta` and :math:`\theta`, scaled so that
   ``volvol`` is the volatility of the variance, as in the book of Bergomi.
   His paper of 2005 gives the first factor a weight of 1 and does not scale,
   so that the volatility of the variance depends on every parameter. The
   factors and the noise of the price are drawn from their joint distribution
   over a step, so only the price depends on the size of the step.

**BrownianExcursion.sample_at() does not use the method of sample().**
   ``sample()`` rotates a bridge to start at its minimum, which needs equal
   steps and is too low with few of them. ``sample_at()`` is the norm of
   three independent bridges, which is exact at any times. Keeping the
   rotation for equally spaced times would have kept their results for a
   seed, but with 4 steps the mean halfway was 0.51 instead of 0.80, and the
   distribution would jump when one time moves a little.

**No Hull-White class with one factor.**
   It is the ``ExtendedVasicekProcess`` with a mean given as a function of
   time. A second class for the same equation would be two things to
   maintain.

**The fractional geometric Brownian motion is the Wick form.**
   Its mean grows at the drift for every Hurst parameter, which is what a
   price model needs, and it is exact. ``stochastic-rs`` applies the Euler
   method to the equation, which for a Hurst parameter above 1/2 tends to a
   process whose logarithm is higher by a known term.

**Correlated fractional Brownian motions share one Hurst parameter.**
   With different ones the correlation has a limit below 1 which depends on
   them (Amblard, Coeurjolly, Lavancier and Philippe, 2013). Below the limit
   the process exists, but the circulant matrix of the Davies-Harte method
   can still have negative eigenvalues near it: with a Hurst parameter of
   0.99 beside a smaller one, the squared correlation was up to 9% too high
   for the matrix. Drawing from the full covariance matrix instead would be
   exact, but it is a second algorithm whose time grows with the cube of the
   number of steps. With one Hurst parameter every
   correlation matrix is allowed and the existing noise is reused.

**The rough models are limited to a Hurst parameter of 1/2.**
   Above it the variance is smoother than that of the classical models, which
   is not what these models are for, and the scheme of the rough Heston model
   does not apply.

**The rough Bergomi variance has its exact distribution at each time.**
   The hybrid scheme replaces the kernel by a constant over each step but the
   last. Its authors use the mean of the kernel; the root mean square is used
   here, which makes the variance of the driving process exactly
   :math:`t^{2H}` and so the mean of the variance the one asked for. The
   correlations in time are approximate either way.

**The rough Heston model uses the scheme of Gatheral.**
   The Euler method needs the variance to be cut off at zero and converges
   very slowly for a small Hurst parameter, and an approximation with several
   ordinary factors has weights to tune. The hybrid quadratic-exponential
   scheme has neither problem: with 256 steps a year its option prices were
   within about 0.0002 of those of the characteristic function for a price
   of 1 and a Hurst parameter of 0.1. Its cost grows with the square of the
   number of steps. It needs equal steps, so there is no ``sample_at()``.

**TGARCHProcess and AGARCHProcess follow the literature.**
   The threshold model is the one of Glosten, Jagannathan and Runkle, and the
   asymmetric model the one of Engle with a shift. ``stochastic-rs`` calls
   the first AGARCH.

**Linear series start from zero, variance models from their long-run state.**
   A linear model started from zero is what a filter computes and matches
   other packages. A variance model started away from its long-run variance
   would need values to be thrown away before it is usable.

**The fractional diffusions accept every Hurst parameter.**
   The Euler method is only known to converge above 1/2, and below it the
   Cox-Ingersoll-Ross and Jacobi versions stay at the boundary. This is
   documented instead of forbidden, because ``stochastic-rs`` allows it and
   the Ornstein-Uhlenbeck version is useful for rough volatility.

**sample_at() of the two-factor Hull-White model is exact.**
   The Euler method of ``sample()`` is unstable when a step is long compared
   with the speed of reversion, and chosen times are often far apart. The
   rate and the factor are normal given the previous ones, so both are drawn
   from that distribution. Their covariance has a closed form which loses
   its precision when the two speeds are close; it is computed by quadrature
   over a short step and doubling instead. A drift which is a function of
   time is refused, as for the Vasicek process.

Performance
-----------

**Step-by-step models use at most six threads.**
   With more, the threads compete for the interpreter: the Heston model was
   slower on 14 threads than on 6. Models computed with whole-array
   operations use every thread.

**Loops are written out per class for one realization.**
   The general loop calls a method per step. Writing the loop of a class out
   with local variables made one GARCH realization five times faster. The
   duplication is accepted, and a test checks each written-out loop against
   the general one.

The project
-----------

**uv, one Makefile, mainstream tools.**
   All dependencies, those of the docs included, are dependency groups in
   ``pyproject.toml``; there are no requirements files. One top-level
   ``Makefile`` holds every command. ``ruff``, ``mypy`` and ``pytest`` with
   ordinary settings. One conventional toolchain is easier to keep than
   several.

**One class per file, and files under 300 lines.**
   The package is one module per process, and small files keep each of them
   readable.

**What a split produces gets a place of its own.**
   A file which is split keeps its name and its place. Its parts go into a
   private subpackage for code, such as ``_diffusion_process`` beside
   ``diffusion_process.py`` or ``_images`` beside ``make_images.py``, and
   into a subdirectory for pages and tests, such as ``comparison/`` beside
   ``comparison.rst``. The folder then shows what belongs together, and
   the parts do not crowd the folder of the files they came from. Tables
   with many rows are written as CSV tables, one line per row, which keeps
   the pages short.

**The docs are rewritten, not appended to.**
   Every change updates the pages it affects in the same pull request, and
   reorganizes them when needed, so that the documentation reads as a guide
   and not as a log of changes.

**Workflows call make targets; scripts are Python in .github/scripts.**
   What runs in CI can be run locally with the same command, and the scripts
   are linted and type checked like the rest.

**Tests and CodeQL run on pull requests and daily, not on merge.**
   A merge has already been tested as a pull request. The daily run catches
   what changes outside the repository.

**The tests on macOS are optional.**
   They are in a workflow of their own, ``tests-macos.yml``, which runs for
   pull requests and daily but is not required to merge. GitHub often has no
   macOS runner free, and a job which gets none within 15 minutes fails its
   workflow: the daily ``Tests`` failed on most days although no test did.
   Running one version of Python on macOS instead of four was tried first
   and did not help.

**A failed daily run gives one issue.**
   The first failure opens it and the next ones comment on it until it is
   closed. The tests on macOS are not reported, as they mostly fail for want
   of a runner.

**The version comes from the git tag.**
   It is written in no file, so a release cannot disagree with its tag.

**Knowledge is kept in the repository.**
   Rules, open work and decisions live in
   ``.github/copilot-instructions.md``, the :doc:`roadmap` and this page,
   not in the private notes of a tool or a person, so that every contributor
   and every coding agent starts from the same state.
