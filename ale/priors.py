#!/usr/bin/env python3
"""
The prior registry and the built-in priors used by Parameter.

Priors are looked up by name in a registry. Five are built in. Each is defined
as a properly normalised density in x over the parameter's bounds:

    "uniform"      Flat between ``lower`` and ``upper``.
    "log-uniform"  Flat in ln(x) between ``lower`` and ``upper`` (density
                   proportional to 1/x). Bounds are given in LINEAR units:
                   for 1e-4 <= Z <= 1e-1 pass lower=1e-4, upper=1e-1, not -4
                   and -1.
    "gaussian"     Normal(central_value, central_err) truncated to the bounds,
                   with prior_kwargs={"central_value": ..., "central_err": ...}.
    "log-normal"   Normal in log10(x), truncated to the bounds, with
                   central_value and central_err in dex: for [Fe/H]-style
                   measurements such as log10(Z) = -2.0 +- 0.1, pass
                   prior_kwargs={"central_value": -2.0, "central_err": 0.1}.
                   Needs a positive lower bound.
    "power-law"    Density proportional to x**exponent, with
                   prior_kwargs={"exponent": ...}, e.g. -2.35 for a Salpeter
                   initial mass function. exponent 0 is uniform and -1 is
                   log-uniform. It must be normalisable over the bounds: a
                   finite upper bound unless exponent < -1, and a positive
                   lower bound unless exponent >= 0.

Names are case-insensitive. Parameter.log_prior reports these densities per
unit of each parameter's own spacing (see Parameter).

Adding your own prior
---------------------
Register it, typically in ``ale/parameter_priors.py``, which is
imported automatically the first time an unknown prior name is looked up:

    from ale.priors import register_prior

    @register_prior("triangle")
    def triangle(x, lower, upper):
        mid, half = (lower + upper) / 2, (upper - lower) / 2
        return max(0.0, 1.0 - abs(x - mid) / half)

    Parameter("mass", 0.7, 2.25, prior="triangle")

The function's first argument is the value x. If it has arguments named
``lower`` and/or ``upper`` the bounds are passed to them; any other arguments
are filled from the Parameter's ``prior_kwargs``. By default the function
returns a probability density for one value at a time; pass
``returns_log=True`` if it returns an ln density and ``vectorized=True`` if it
works on NumPy arrays. It is only called for values inside the bounds.

A callable can also be passed directly as a Parameter's ``prior=`` without
registering it. It follows the same rules (``vectorized_prior=True`` marks it
as vectorised). To be restored when loading, it must then be a module-level
function in an importable module; registered priors are restored by name.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np


_SQRT2 = math.sqrt(2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


# ======================================================================
# Prior registry
# ======================================================================

@dataclass(frozen=True)
class PriorSpec:
    """
    A registered prior and how to call it.

    Attributes
    ----------
    name : str
        Registry name (lower case).
    func : callable
        The prior function, ``func(x, [lower=], [upper=], **prior_kwargs)``.
    returns_log : bool
        True if func returns an ln density, False if it returns a density.
    vectorized : bool
        True if func accepts and returns NumPy arrays.
    wants_lower, wants_upper : bool
        Whether func takes ``lower`` / ``upper`` arguments.
    required : tuple of str
        prior_kwargs that must be supplied.
    allowed : tuple of str or None
        prior_kwargs that may be supplied (None means any).
    scalar_func : callable or None
        Optional fast version for a single float, called as
        ``scalar_func(x, lower, upper, **prior_kwargs)`` and returning the log
        density. Used by the built-in priors.
    check : callable or None
        Optional ``check(lower, upper, **prior_kwargs)`` that raises
        ValueError if the settings are unusable.
    trusted : bool
        Internal: set only for the five built-in priors, which are plain
        arithmetic that cannot return NaN or a negative density for in-bounds
        values. Trusted priors are evaluated over a whole column at once and
        their output is not checked. Never set for registered user priors.
    """

    name: str
    func: Callable
    returns_log: bool
    vectorized: bool
    wants_lower: bool
    wants_upper: bool
    required: Tuple[str, ...] = ()
    allowed: Optional[Tuple[str, ...]] = ()
    scalar_func: Optional[Callable] = None
    check: Optional[Callable] = None
    trusted: bool = False

    def call_kwargs(self, lower: float, upper: float, kwargs: dict) -> dict:
        """The keyword arguments func is called with: prior_kwargs plus the bounds it asks for."""
        call = dict(kwargs)
        if self.wants_lower:
            call["lower"] = lower
        if self.wants_upper:
            call["upper"] = upper
        return call

    def check_kwargs(self, kwargs: dict, label: str):
        """Raise ValueError if prior_kwargs are missing or not accepted."""
        missing = [k for k in self.required if k not in kwargs]
        if missing:
            raise ValueError(f"{label}: prior '{self.name}' needs prior_kwargs {missing}.")
        if self.allowed is not None:
            unknown = sorted(set(kwargs) - set(self.allowed))
            if unknown:
                raise ValueError(
                    f"{label}: prior '{self.name}' does not accept prior_kwargs {unknown}; "
                    f"it accepts {list(self.allowed)}."
                )

    def log_density(self, x: np.ndarray, call_kwargs: dict, label: str) -> np.ndarray:
        """
        ln density (per unit x) for a 1-D array of in-bounds values, with the
        output checked. call_kwargs comes from call_kwargs().
        """
        if self.vectorized:
            out = np.asarray(self.func(x, **call_kwargs), dtype=float)
            if out.shape != x.shape:
                out = np.broadcast_to(out, x.shape) if out.ndim == 0 else out
            if out.shape != x.shape:
                raise ValueError(
                    f"{label}: vectorized prior '{self.name}' returned shape {out.shape} "
                    f"for input of shape {x.shape}."
                )
        else:
            out = np.fromiter((self.func(v, **call_kwargs) for v in x), dtype=float, count=x.size)

        if self.returns_log:
            if np.any(np.isnan(out)) or np.any(out == np.inf):
                raise ValueError(f"{label}: prior '{self.name}' returned a NaN or +inf ln density.")
            return out
        if np.any(np.isnan(out)) or np.any(out < 0):
            raise ValueError(f"{label}: prior '{self.name}' returned a negative or NaN density.")
        with np.errstate(divide="ignore"):
            return np.log(out)  # a density of 0 gives -inf without a warning


_PRIORS: Dict[str, PriorSpec] = {}
_ALIASES: Dict[str, str] = {}
_USER_PRIORS_MODULE = f"{__package__}.parameter_priors" if __package__ else "parameter_priors"
_user_priors_loaded = False


def _inspect_prior_function(func: Callable):
    """
    Work out how to call a prior function: whether it takes lower/upper and
    which keyword arguments it requires/accepts. Raises TypeError if it
    cannot be called as func(x, ...).
    """
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        # Some built-ins (e.g. NumPy ufuncs) have no inspectable signature:
        # they can only be called as func(x).
        return False, False, (), ()

    params = list(signature.parameters.values())
    first_ok = params and params[0].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.VAR_POSITIONAL,
    )
    rest = params[1:]
    if not first_ok or any(p.kind is inspect.Parameter.POSITIONAL_ONLY for p in rest):
        raise TypeError(
            f"Prior {getattr(func, '__name__', func)!r} must take the value x as its first argument, "
            f"followed by optional 'lower', 'upper' and keyword arguments; its signature is {signature}."
        )

    named = [p for p in rest if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)]
    names = {p.name for p in named}
    others = [p for p in named if p.name not in ("lower", "upper")]
    required = tuple(p.name for p in others if p.default is inspect.Parameter.empty)
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in rest)
    allowed = None if takes_any else tuple(p.name for p in others)
    return "lower" in names, "upper" in names, required, allowed


def _make_spec(name, func, *, returns_log=False, vectorized=False, scalar_func=None, check=None) -> PriorSpec:
    if not callable(func):
        raise TypeError(f"Prior '{name}' must be callable.")
    wants_lower, wants_upper, required, allowed = _inspect_prior_function(func)
    return PriorSpec(
        name=name, func=func, returns_log=returns_log, vectorized=vectorized,
        wants_lower=wants_lower, wants_upper=wants_upper, required=required,
        allowed=allowed, scalar_func=scalar_func, check=check,
    )


def register_prior(name: str, func: Optional[Callable] = None, *, returns_log: bool = False,
                   vectorized: bool = False, aliases=(), check: Optional[Callable] = None,
                   scalar_func: Optional[Callable] = None, overwrite: bool = False):
    """
    Add a prior to the registry. Usable directly or as a decorator:

        register_prior("triangle", triangle)

        @register_prior("triangle")
        def triangle(x, lower, upper): ...

    Parameters
    ----------
    name : str
        Name used as ``Parameter(prior=name)``; case-insensitive.
    func : callable, optional
        The prior function (omit when used as a decorator).
    returns_log : bool, optional
        True if func returns an ln density. Default False (a density).
    vectorized : bool, optional
        True if func accepts and returns NumPy arrays. Default False.
    aliases : iterable of str, optional
        Extra names for the same prior.
    check : callable, optional
        ``check(lower, upper, **prior_kwargs)`` raising ValueError for
        unusable settings; run when a Parameter is created.
    scalar_func : callable, optional
        Fast single-value version returning the ln density, called as
        ``scalar_func(x, lower, upper, **prior_kwargs)``.
    overwrite : bool, optional
        Allow replacing an existing prior with the same name. Default False.

    Returns
    -------
    callable
        func, unchanged (so it can be used as a decorator).
    """
    if func is None:
        return lambda f: register_prior(name, f, returns_log=returns_log, vectorized=vectorized,
                                        aliases=aliases, check=check, scalar_func=scalar_func,
                                        overwrite=overwrite)

    key = name.strip().lower()
    if not key or key == "custom":
        raise ValueError(f"'{name}' cannot be used as a prior name.")
    keys = [key] + [a.strip().lower() for a in aliases]
    for k in keys:
        if not overwrite and (k in _PRIORS or k in _ALIASES):
            raise ValueError(f"A prior named '{k}' is already registered; pass overwrite=True to replace it.")

    _PRIORS[key] = _make_spec(key, func, returns_log=returns_log, vectorized=vectorized,
                              scalar_func=scalar_func, check=check)
    for alias in keys[1:]:
        _ALIASES[alias] = key
    return func


def unregister_prior(name: str):
    """Remove a prior (and its aliases) from the registry."""
    key = _ALIASES.get(name.strip().lower(), name.strip().lower())
    if key not in _PRIORS:
        raise KeyError(f"No prior named '{name}' is registered.")
    del _PRIORS[key]
    for alias in [a for a, target in _ALIASES.items() if target == key]:
        del _ALIASES[alias]


def _load_user_priors():
    """Import parameter_priors.py once, so priors registered there are available."""
    global _user_priors_loaded
    if _user_priors_loaded:
        return
    _user_priors_loaded = True
    try:
        importlib.import_module(_USER_PRIORS_MODULE)
    except ModuleNotFoundError as error:
        if error.name != _USER_PRIORS_MODULE:
            raise  # the priors file exists but imports something missing


def get_prior(name: str) -> PriorSpec:
    """
    Look up a registered prior by name (case-insensitive).

    Raises
    ------
    KeyError
        If no prior with that name is registered.
    """
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _PRIORS:
        _load_user_priors()
        key = _ALIASES.get(key, key)
    try:
        return _PRIORS[key]
    except KeyError:
        raise KeyError(f"Unknown prior '{name}'. Registered priors: {available_priors()}.") from None


def available_priors() -> list:
    """Names of all registered priors."""
    return sorted(_PRIORS)


def _registered_name_for(func: Callable) -> Optional[str]:
    """Registry name of func if it is a registered prior function, else None."""
    for key, spec in _PRIORS.items():
        if spec.func is func:
            return key
    return None


# ---------------------------- built-in priors -----------------------------

def _uniform_log_norm(lower, upper):
    width = upper - lower
    return -math.log(width) if math.isfinite(width) else 0.0


def _uniform(x, lower, upper):
    return np.full(np.shape(x), _uniform_log_norm(lower, upper))


def _uniform_scalar(x, lower, upper):
    return _uniform_log_norm(lower, upper)


def _log_uniform_log_norm(lower, upper):
    return -math.log(math.log(upper / lower)) if math.isfinite(upper) else 0.0


def _log_uniform(x, lower, upper):
    return -np.log(x) + _log_uniform_log_norm(lower, upper)


def _log_uniform_scalar(x, lower, upper):
    return -math.log(x) + _log_uniform_log_norm(lower, upper)


def _check_log_uniform(lower, upper):
    if not lower > 0:
        raise ValueError(
            f"a log-uniform prior needs a positive lower bound given in linear units (got lower={lower}). "
            "For example, for 1e-4 <= x <= 1e-1 pass lower=1e-4, upper=1e-1, not -4 and -1."
        )


def _standard_normal_mass(a, b):
    """P(a <= Z <= b) for a standard normal Z, accurate in either tail."""
    if a >= 0:
        return 0.5 * (math.erfc(a / _SQRT2) - math.erfc(b / _SQRT2))
    if b <= 0:
        return 0.5 * (math.erfc(-b / _SQRT2) - math.erfc(-a / _SQRT2))
    return 1.0 - 0.5 * math.erfc(-a / _SQRT2) - 0.5 * math.erfc(b / _SQRT2)


def _gaussian_log_norm(lower, upper, central_value, central_err):
    """
    ln of the normalising constant of a normal truncated to [lower, upper]:
        ln(sigma * sqrt(2*pi)) + ln P(lower <= X <= upper)
    """
    mass = _standard_normal_mass((lower - central_value) / central_err, (upper - central_value) / central_err)
    return math.log(central_err) + _LOG_SQRT_2PI + math.log(mass)


def _gaussian(x, lower, upper, central_value, central_err):
    # Truncated normal ln density, written out by hand:
    #   ln p(x) = -0.5 * ((x - mu) / sigma)**2 - ln(sigma * sqrt(2*pi)) - ln P(lower <= X <= upper)
    z = (x - central_value) / central_err
    return -0.5 * z * z - _gaussian_log_norm(lower, upper, central_value, central_err)


_gaussian_scalar = _gaussian  # plain arithmetic, so it already works on a float


def _check_gaussian(lower, upper, central_value, central_err):
    if not (math.isfinite(central_err) and central_err > 0):
        raise ValueError(f"central_err must be a positive number (got {central_err}).")
    if not math.isfinite(central_value):
        raise ValueError(f"central_value must be finite (got {central_value}).")
    mass = _standard_normal_mass((lower - central_value) / central_err, (upper - central_value) / central_err)
    if mass <= 0:
        raise ValueError("the bounds are so far from central_value that the gaussian has no mass between them.")


register_prior("uniform", _uniform, returns_log=True, vectorized=True, scalar_func=_uniform_scalar)
register_prior("log-uniform", _log_uniform, returns_log=True, vectorized=True,
               scalar_func=_log_uniform_scalar, check=_check_log_uniform)
register_prior("gaussian", _gaussian, returns_log=True, vectorized=True,
               scalar_func=_gaussian_scalar, check=_check_gaussian)


_LN10 = math.log(10.0)


def _log_normal_log_norm(lower, upper, central_value, central_err):
    """ln of the normalising constant of a Gaussian in log10(x) truncated to [lower, upper]."""
    a = (math.log10(lower) - central_value) / central_err
    b = (math.log10(upper) - central_value) / central_err if math.isfinite(upper) else math.inf
    return math.log(central_err) + _LOG_SQRT_2PI + math.log(_standard_normal_mass(a, b)) + math.log(_LN10)


def _log_normal(x, lower, upper, central_value, central_err):
    # Gaussian in log10(x), as a density in x:
    #   ln p(x) = -0.5 * z**2 - ln(sigma * sqrt(2*pi)) - ln P(lower <= X <= upper) - ln(x * ln 10),
    #   z = (log10(x) - mu) / sigma, with mu and sigma in dex.
    z = (np.log10(x) - central_value) / central_err
    return -0.5 * z * z - np.log(x) - _log_normal_log_norm(lower, upper, central_value, central_err)


def _log_normal_scalar(x, lower, upper, central_value, central_err):
    z = (math.log10(x) - central_value) / central_err
    return -0.5 * z * z - math.log(x) - _log_normal_log_norm(lower, upper, central_value, central_err)


def _check_log_normal(lower, upper, central_value, central_err):
    if not lower > 0:
        raise ValueError(
            f"a log-normal prior needs a positive lower bound given in linear units (got lower={lower})."
        )
    if not (math.isfinite(central_err) and central_err > 0):
        raise ValueError(f"central_err must be a positive number of dex (got {central_err}).")
    if not math.isfinite(central_value):
        raise ValueError(f"central_value must be finite (got {central_value}).")
    b = (math.log10(upper) - central_value) / central_err if math.isfinite(upper) else math.inf
    if _standard_normal_mass((math.log10(lower) - central_value) / central_err, b) <= 0:
        raise ValueError("the bounds are so far from central_value that the log-normal has no mass between them.")


def _power_law_log_norm(lower, upper, exponent):
    """ln of the integral of x**exponent over [lower, upper], computed without overflow."""
    beta = exponent + 1.0
    if beta == 0.0:
        return math.log(math.log(upper / lower))
    if beta > 0:
        # (upper**beta - lower**beta) / beta = upper**beta * (1 - (lower/upper)**beta) / beta
        return beta * math.log(upper) + math.log1p(-((lower / upper) ** beta)) - math.log(beta)
    # (lower**beta - upper**beta) / -beta = lower**beta * (1 - (upper/lower)**beta) / -beta
    ratio = 0.0 if math.isinf(upper) else (upper / lower) ** beta
    return beta * math.log(lower) + math.log1p(-ratio) - math.log(-beta)


def _power_law(x, lower, upper, exponent):
    # ln p(x) = exponent * ln(x) - ln(integral of x**exponent over the bounds)
    log_norm = _power_law_log_norm(lower, upper, exponent)
    if exponent == 0.0:
        return np.full(np.shape(x), -log_norm)
    return exponent * np.log(x) - log_norm


def _power_law_scalar(x, lower, upper, exponent):
    log_norm = _power_law_log_norm(lower, upper, exponent)
    if exponent == 0.0:
        return -log_norm
    if x == 0.0:
        return -math.inf  # exponent > 0 here, since a negative exponent needs lower > 0
    return exponent * math.log(x) - log_norm


def _check_power_law(lower, upper, exponent):
    if not math.isfinite(exponent):
        raise ValueError(f"exponent must be finite (got {exponent}).")
    if exponent < 0 and not lower > 0:
        raise ValueError(f"a power law with a negative exponent needs a positive lower bound (got lower={lower}).")
    if lower < 0:
        raise ValueError(f"a power-law prior needs lower >= 0 (got lower={lower}).")
    if math.isinf(upper) and exponent >= -1:
        raise ValueError(
            "a power law with exponent >= -1 cannot be normalised up to infinity; give a finite upper bound."
        )
    if exponent == -1 and not lower > 0:
        raise ValueError("a power law with exponent -1 needs a positive lower bound.")


register_prior("log-normal", _log_normal, returns_log=True, vectorized=True,
               scalar_func=_log_normal_scalar, check=_check_log_normal)
register_prior("power-law", _power_law, returns_log=True, vectorized=True,
               scalar_func=_power_law_scalar, check=_check_power_law)

for _name in ("uniform", "log-uniform", "gaussian", "log-normal", "power-law"):
    _PRIORS[_name] = dataclasses.replace(_PRIORS[_name], trusted=True)
del _name
