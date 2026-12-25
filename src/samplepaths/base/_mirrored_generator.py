"""Generator of the second half of antithetic realizations."""

from typing import Any

import numpy as np
from numpy.random import Generator

from .._compat import override

#: What a process may use of the generator: the normal numbers.
_MIRRORED = frozenset({"bit_generator", "normal", "standard_normal"})


class MirroredGenerator(Generator):
    """Generator which returns normal numbers with the opposite sign.

    Started from the state of another generator, it draws the same normal
    numbers mirrored at their mean. Every other kind of random number is
    refused, so that a process which needs one cannot return realizations
    which are only partly antithetic.

    :param bit_generator: the source of randomness
    """

    @override
    def __getattribute__(self, name: str) -> Any:
        if not name.startswith("_") and name not in _MIRRORED:
            raise NotImplementedError(
                "Antithetic sampling needs a process driven by normal random numbers "
                f"only, and this process uses `{name}` of its generator."
            )
        return super().__getattribute__(name)

    @override
    def normal(self, loc: Any = 0.0, scale: Any = 1.0, size: Any = None) -> Any:
        """Draw normal numbers, mirrored at their mean.

        :param loc: the mean
        :param scale: the standard deviation
        :param size: the shape of the result
        :returns: the mirrored numbers
        """
        return loc - super().normal(0.0, scale, size)

    @override
    def standard_normal(self, size: Any = None, dtype: Any = np.float64, out: Any = None) -> Any:
        """Draw standard normal numbers with the opposite sign.

        :param size: the shape of the result
        :param dtype: the type of the result
        :param out: an array to write the result to
        :returns: the mirrored numbers
        """
        drawn = super().standard_normal(size, dtype, out)
        return -drawn if out is None else np.negative(drawn, out=out)
