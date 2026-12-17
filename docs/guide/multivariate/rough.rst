Rough volatility
================

Measured volatility moves up and down more abruptly over short times than a
Brownian motion does: it behaves like a fractional Brownian motion with a
Hurst parameter near 0.1. Rough models reproduce this, and with it the steep
skew of options with a short maturity. Both take the parameter ``hurst``, at
most 1/2; the smaller, the rougher.

Rough Bergomi model
-------------------

.. image:: /_static/rough_bergomi_model.png
    :scale: 50%

In a :py:class:`~samplepaths.multivariate.RoughBergomiModel` the variance is
lognormal:

.. math::

    V_t = \xi(t) \exp\left( \eta Y_t - \frac{\eta^2}{2} t^{2H} \right),
    \qquad Y_t = \sqrt{2H} \int_0^t (t - s)^{H - 1/2} dW_s

``volvol`` is :math:`\eta`, and ``forward_variance`` is :math:`\xi(t)`, the
mean of the variance, a number or a function of time. ``correlation`` links
the price and the variance.

.. code-block:: python

    from samplepaths import RoughBergomiModel

    model = RoughBergomiModel(
        hurst=0.1, volvol=1.5, correlation=-0.7, forward_variance=lambda t: 0.04 + 0.01 * t
    )
    price, variance = model.sample(252)

Rough Heston model
------------------

.. image:: /_static/rough_heston_model.png
    :scale: 50%

A :py:class:`~samplepaths.multivariate.RoughHestonModel` takes the parameters
of a Heston model and ``hurst``, and is a Heston model for ``hurst=0.5``. Its
variance reverts to a mean and can reach zero, where it spends much of its
time when ``vol`` is large.

.. code-block:: python

    from samplepaths import RoughHestonModel

    model = RoughHestonModel(hurst=0.1, speed=0.5, mean=0.04, vol=0.15, correlation=-0.7)
    price, variance = model.sample(252)

Speed
-----

Each new variance depends on all the earlier ones. The rough Bergomi model
computes this for all steps at once. The rough Heston model advances step by
step, so its time grows with the square of the number of increments.
