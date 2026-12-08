#!/usr/bin/python3

"""
User-defined priors for the "Parameter" class. This file is empty by default.

Priors registered here are imported automatically the first time a Parameter
asks for a prior name that is not built in, so they can be used by name
(``Parameter("mass", 0.7, 2.25, prior="triangle")``) and are restored by name
when parameter files are loaded.

The function's first argument is the value x. If it has arguments named
``lower`` and/or ``upper`` the parameter's bounds are passed to them; any other
arguments are filled from the Parameter's ``prior_kwargs``. It should return
the probability density at x (or the ln density, with ``returns_log=True``).
It is only called for values inside the bounds. Add ``vectorized=True`` if it
works on NumPy arrays.

Example:

    from ale.priors import register_prior

    @register_prior("triangle")
    def triangle(x, lower, upper):
        mid, half = (lower + upper) / 2, (upper - lower) / 2
        return max(0.0, 1.0 - abs(x - mid) / half)
"""
