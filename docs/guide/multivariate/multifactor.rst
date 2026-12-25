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
