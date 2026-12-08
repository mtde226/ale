"""Stands in for parameter_priors.py in the lazy-loading test: registers a prior on import."""

from ale.priors import register_prior


@register_prior("lazy_triangle")
def lazy_triangle(x, lower, upper):
    mid, half = (lower + upper) / 2, (upper - lower) / 2
    return max(0.0, 1.0 - abs(x - mid) / half)
