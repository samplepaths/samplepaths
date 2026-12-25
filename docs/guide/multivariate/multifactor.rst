Volatility with several factors
===============================

With one source of randomness for the variance, a model has one speed at
which its volatility changes. Market volatility has several: it jumps up and
calms down within weeks, around a level which changes over years. The models
on this page have a fast factor and a slow one.

Double Heston model
-------------------

.. image:: /_static/double_heston_model.png
    :scale: 50%

In a :py:class:`~samplepaths.multivariate.DoubleHestonModel` the variance of
the price is the sum of two independent Cox-Ingersoll-Ross processes, each
correlated with its own part of the price:

.. math::

    dS_t &= \mu S_t dt + \sqrt{V^1_t} S_t dW^1_t + \sqrt{V^2_t} S_t dW^2_t \\
    dV^i_t &= \kappa_i (\theta_i - V^i_t) dt + \xi_i \sqrt{V^i_t} dZ^i_t

The parameters are those of the Heston model. All but ``drift`` take a pair
with one value per variance, or a number for both. A realization has three
components: the price and the two variances, whose sum is the variance of the
price.

.. code-block:: python

    from samplepaths import DoubleHestonModel

    model = DoubleHestonModel(
        speed=(5.0, 0.5), mean=(0.02, 0.02), vol=(0.4, 0.1), correlation=(-0.8, -0.4)
    )
    price, fast, slow = model.sample(252)

The variances are drawn from their exact distributions and the price uses the
discretization of Andersen, as in the Heston model.

Two-factor Bergomi model
------------------------

.. image:: /_static/two_factor_bergomi_model.png
    :scale: 50%

In a :py:class:`~samplepaths.multivariate.TwoFactorBergomiModel` the variance
is lognormal around a mean which is chosen freely:

.. math::

    V_t = \xi(t) \exp\left( \omega Y_t - \frac{\omega^2}{2} \operatorname{Var}(Y_t) \right),
    \qquad Y_t = \alpha \left( (1 - \theta) X^1_t + \theta X^2_t \right)

:math:`X^1` and :math:`X^2` are Ornstein-Uhlenbeck processes which start from
zero, and the constant :math:`\alpha` makes :math:`\omega` the volatility of
the variance.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Parameter
     - Symbol
     - Meaning
   * - ``volvol``
     - :math:`\omega`
     - the volatility of the variance
   * - ``weight``
     - :math:`\theta`
     - the weight of the second factor, from 0 to 1
   * - ``speed``
     - :math:`\kappa_1, \kappa_2`
     - how fast each factor reverts to zero
   * - ``factor_correlation``
     -
     - the correlation of the two factors with each other
   * - ``correlation``
     -
     - the correlation of each factor with the price
   * - ``forward_variance``
     - :math:`\xi(t)`
     - the mean of the variance, a number or a function of time

The three correlations must be possible together: factors which are both close
to the price cannot be far from each other, and other values raise a
``ValueError``.

.. code-block:: python

    from samplepaths import TwoFactorBergomiModel

    model = TwoFactorBergomiModel(
        volvol=2.0, weight=0.3, speed=(6.0, 0.3), correlation=(-0.7, -0.4),
        forward_variance=lambda t: 0.04 + 0.01 * t,
    )
    price, variance = model.sample(252)

The variance has its exact distribution for any number of steps, and the price
uses the Euler method. With a suitable fast and slow factor the model comes
close to the rough Bergomi model on the :doc:`next page <rough>` over a range
of times.
