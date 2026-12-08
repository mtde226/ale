"""Module-level custom priors used by the tests (importable, so they survive save/load)."""

import numpy as np


def triangle_prior(x, lower, upper):
    """Triangular density peaking at the midpoint; takes bounds."""
    mid = 0.5 * (lower + upper)
    half = 0.5 * (upper - lower)
    return max(0.0, 1.0 - abs(x - mid) / half)


def exp_prior(x):
    """Unnormalised exponential density; takes only x and works on arrays."""
    return np.exp(-np.asarray(x))


def helium(Y_p, Z, dYdZ=1.5):
    """Helium enrichment law with a fixed default slope (importable, so a map using it can be saved)."""
    return Y_p + dYdZ * Z


def network_label(net):
    """Categorical pass-through check: maps labels to labels."""
    return net
