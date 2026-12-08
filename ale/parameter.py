#!/usr/bin/env python3
"""
Parameter: one input dimension of an emulator (e.g. one simulator parameter).

Priors
------
A continuous parameter's prior is a registered prior name (see priors.py for
the five built-in priors and for registering your own), a callable, or None
for the default: "log-uniform" when ``log_space`` is True and "uniform"
otherwise. Settings go in ``prior_kwargs``.

``log_prior`` reports the prior density per unit of each parameter's own
spacing: per unit of x for linear parameters, per unit of ln x for log-spaced
ones (adding the change-of-variables term ln x). So a log-uniform prior on a
log-spaced parameter gives the constant -ln(ln(upper / lower)), just as a
uniform prior on a linear parameter gives -ln(upper - lower). With an infinite
bound these cannot be normalised and the constant is 0.

Parameter kinds
---------------
``kind`` is "continuous", "discrete" or "categorical", and is inferred when
not given.

* Continuous parameters use the priors above.
* Discrete parameters take ``discrete_steps``, a list of numbers that have an
  order and distances between them (e.g. opacity tables). They are stored as a
  sorted float array and ``lower``/``upper`` are set from them. By default every
  step's probability is the width of the region of values that snaps to it,
  so the parameter is uniform over its range (in log space when
  ``log_space=True``); ``weights`` gives each step its own probability, or a
  registered prior (e.g. "gaussian") gives each step its density times its
  region width, normalised. ``snap`` moves values to the nearest step.
  ``log_prior`` treats any value inside the bounds as belonging to its nearest
  step's region and returns that step's probability spread over the region (a
  density), so a sampler moving continuously visits each step with exactly its
  probability; ``probabilities()`` gives the step probabilities themselves.
  ``contains`` stays strict: only the steps themselves are allowed values.
* Categorical parameters take ``categories``, labels with no order or
  distance (e.g. a choice of nuclear network). They have no bounds and no
  ``snap``; ``weights`` sets their probabilities, and ``one_hot`` encodes them
  for ML models. Their ``log_prior`` is an ln probability.

``to_unit``/``from_unit`` map discrete parameters like continuous ones
(keeping the steps' real spacing) and then snap, and map categorical labels to
and from equal-width bins of [0, 1].
"""

from __future__ import annotations

import bisect
import importlib
import json
import math
import os
import warnings
from dataclasses import dataclass, field, fields
from typing import Callable, Optional, Union

import numpy as np

from .priors import PriorSpec, _make_spec, _registered_name_for, get_prior


FORMAT_VERSION = 1


# ======================================================================
# Parameter
# ======================================================================

KINDS = ("continuous", "discrete", "categorical")
_STEP_RTOL = 1e-9  # a value counts as a discrete step if within this relative distance of it


def _logsumexp(values: np.ndarray) -> float:
    """ln(sum(exp(values))) without overflow; -inf if every value is -inf."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return -math.inf
    peak = finite.max()
    return peak + math.log(np.exp(finite - peak).sum())


def _label_family(label) -> Optional[str]:
    """'str', 'bool' or 'number' for an allowed categorical label, else None."""
    if isinstance(label, (bool, np.bool_)):
        return "bool"
    if isinstance(label, str):
        return "str"
    if isinstance(label, (int, float, np.integer, np.floating)):
        return "number"
    return None


class _FrozenDict(dict):
    """
    A dict that cannot be changed after creation. Used for prior_kwargs so a
    Parameter stays immutable.
    """

    def _readonly(self, *args, **kwargs):
        raise TypeError("prior_kwargs cannot be changed; use Parameter.replace(prior_kwargs=...).")

    __setitem__ = __delitem__ = __ior__ = _readonly
    clear = pop = popitem = setdefault = update = _readonly

    def __reduce__(self):
        return (_FrozenDict, (dict(self),))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def _read_only(array: np.ndarray) -> np.ndarray:
    """Mark a NumPy array as read-only and return it."""
    array.flags.writeable = False
    return array


@dataclass(eq=False, frozen=True)
class Parameter:
    """
    A single emulator input parameter.

    A Parameter cannot be changed once created: it is checked once on
    construction, and its derived values (sorted steps, normalised weights,
    cached probabilities) can never go out of date. To change something,
    make a modified copy with ``p.replace(upper=3.0)``.

    There are three kinds:

    * "continuous": any value between ``lower`` and ``upper``, with a
      registered or custom prior.
    * "discrete": one of the numbers in ``discrete_steps`` (ordered, with
      distances, e.g. opacity tables). ``lower``/``upper`` are set from the
      steps.
    * "categorical": one of the labels in ``categories`` (no order or
      distance, e.g. a choice of network). No bounds.

    The kind is inferred when not given: categories -> categorical,
    discrete_steps -> discrete, bounds -> continuous.

    Attributes
    ----------
    name : str or None
        Parameter name. Used as the key in a ParameterSet and as the default
        file name when saving.
    lower, upper : float or None
        Continuous: bounds in linear (physical) units; a missing bound becomes
        -inf / inf. Discrete: set from discrete_steps. Categorical: None.
    kind : str or None
        "continuous", "discrete" or "categorical" (inferred if None).
    discrete_steps : array-like of float or None
        Allowed values of a discrete parameter; stored as a sorted, read-only
        float array.
    categories : sequence or None
        Labels of a categorical parameter (all str, all bool, or all
        numbers); stored as a tuple. Order is kept and defines the index and
        one-hot encoding.
    log_space : bool
        Continuous: grid/sample logarithmically (bounds positive, in linear
        units). Discrete: measure distances between steps in log space.
    prior : str, callable or None
        Continuous: a registered prior name or callable; None means
        log-uniform if log_space else uniform. Discrete: optionally a
        registered prior or callable; each step's probability is then the
        density at the step times the width of its region, normalised. None
        means uniform over the range: each step's
        probability is the width of the region that snaps to it (in log
        space when log_space is True). Categorical:
        must be None (use weights).
    prior_kwargs : dict
        Settings for the prior, e.g. {"central_value": 1.0, "central_err": 0.1}.
        Stored read-only.
    weights : array-like, dict or None
        Discrete/categorical only: relative probability of each step or
        category, either aligned with discrete_steps/categories or as a
        {value: weight} dict. Normalised to sum to 1 and stored aligned and
        read-only.
    vectorized_prior : bool
        For a callable passed directly as prior: True if it works on arrays.
    """

    name: Optional[str] = None
    lower: Optional[float] = None
    upper: Optional[float] = None
    kind: Optional[str] = None
    discrete_steps: Optional[np.ndarray] = None
    categories: Optional[tuple] = None
    log_space: bool = False
    prior: Union[str, Callable, None] = None
    prior_kwargs: dict = field(default_factory=dict)
    weights: Optional[np.ndarray] = None
    vectorized_prior: bool = False

    # Derived state, computed once on construction; not part of equality or repr.
    _spec: Optional[PriorSpec] = field(default=None, init=False, repr=False, compare=False)
    _log_probs: Optional[np.ndarray] = field(default=None, init=False, repr=False, compare=False)
    # Continuous only: the prior's call arguments, built once (the Parameter cannot change).
    _call_kwargs: Optional[dict] = field(default=None, init=False, repr=False, compare=False)
    _default_call_kwargs: Optional[dict] = field(default=None, init=False, repr=False, compare=False)
    _uniform_log_probs: Optional[np.ndarray] = field(default=None, init=False, repr=False, compare=False)
    # Discrete only: ln of each step's region width in the parameter's own
    # spacing (x units, or ln x units when log_space); see _discrete_widths.
    _log_widths_spacing: Optional[np.ndarray] = field(default=None, init=False, repr=False, compare=False)
    _category_lookup: Optional[dict] = field(default=None, init=False, repr=False, compare=False)
    _category_family: Optional[str] = field(default=None, init=False, repr=False, compare=False)
    _category_sorted: Optional[tuple] = field(default=None, init=False, repr=False, compare=False)
    _step_list: Optional[tuple] = field(default=None, init=False, repr=False, compare=False)

    # ------------------------------------------------------------------
    # Construction and validation
    # ------------------------------------------------------------------

    def _set(self, **values):
        """Set fields during construction (the dataclass is frozen)."""
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __post_init__(self):
        label = f"Parameter '{self.name}'"

        if self.kind is not None:
            if not isinstance(self.kind, str) or self.kind.strip().lower() not in KINDS:
                raise ValueError(f"{label}: kind must be one of {KINDS} (got {self.kind!r}).")
            self._set(kind=self.kind.strip().lower())

        if self.discrete_steps is not None and self.categories is not None:
            raise ValueError(f"{label}: give either discrete_steps or categories, not both.")
        if self.discrete_steps is not None:
            if self.kind not in (None, "discrete"):
                raise ValueError(f"{label}: discrete_steps were given but kind is '{self.kind}'.")
            self._set(kind="discrete")
            steps = self._sort_steps(self.discrete_steps, label)[0]
            for attr, value in (("lower", steps[0]), ("upper", steps[-1])):
                given = getattr(self, attr)
                if given is not None and float(given) != value:
                    raise ValueError(
                        f"{label}: {attr}={given} does not match discrete_steps ({value}); "
                        "for discrete parameters the bounds are set from the steps."
                    )
        elif self.categories is not None:
            if self.kind not in (None, "categorical"):
                raise ValueError(f"{label}: categories were given but kind is '{self.kind}'.")
            self._set(kind="categorical")
        elif self.kind is None and (self.lower is not None or self.upper is not None):
            self._set(kind="continuous")

        self._set(prior_kwargs=_FrozenDict(self.prior_kwargs or {}))
        if callable(self.prior):
            self._set(prior=_registered_name_for(self.prior) or self.prior)
        if isinstance(self.prior, str):
            self._set(prior=get_prior(self.prior).name)  # validates the name and stores it canonically
        self._set(_spec=self._build_prior_spec())

        if self.kind == "continuous":
            self._validate_continuous(label)
            self._set(
                _call_kwargs=self._spec.call_kwargs(self.lower, self.upper, self.prior_kwargs),
                _default_call_kwargs=self._default_spec().call_kwargs(self.lower, self.upper, {}),
            )
        elif self.kind == "discrete":
            self._validate_discrete(label)
        elif self.kind == "categorical":
            self._validate_categorical(label)
        # kind None: a blank Parameter, nothing to check

        for name in ("discrete_steps", "weights", "_log_probs", "_uniform_log_probs", "_log_widths_spacing"):
            value = getattr(self, name)
            if isinstance(value, np.ndarray):
                _read_only(value)

    def replace(self, **changes) -> "Parameter":
        """
        A new Parameter with some fields changed, checked like any new
        Parameter. The original is not modified.

        Changing discrete_steps also resets the bounds, which are derived
        from the steps. If the parameter has weights and the steps or
        categories change, new weights (or weights=None) must be given,
        because the old ones no longer line up.

        Examples
        --------
        >>> wider = mass.replace(upper=3.0)
        >>> finer = opacity.replace(discrete_steps=[0.01, 0.03, 0.1])
        """
        current = {f.name: getattr(self, f.name) for f in fields(self) if f.init}
        if "discrete_steps" in changes:
            for bound in ("lower", "upper"):
                if bound not in changes:
                    current[bound] = None
        if ("discrete_steps" in changes or "categories" in changes) and "weights" not in changes \
                and self.weights is not None:
            raise ValueError(
                f"Parameter '{self.name}': the values changed, so the old weights no longer line up; "
                "pass weights=... (or weights=None)."
            )
        if "prior" in changes and "prior_kwargs" not in changes:
            current["prior_kwargs"] = {}
        current.update(changes)
        return Parameter(**current)

    def __reduce__(self):
        # Pickle / copy by re-running the constructor, so a copy is checked
        # again and its arrays are read-only.
        init_values = tuple(
            dict(v) if isinstance(v, _FrozenDict) else v
            for v in (getattr(self, f.name) for f in fields(self) if f.init)
        )
        return (Parameter, init_values)

    def __hash__(self):
        return hash((self.name, self.kind, self.lower, self.upper, self.log_space))

    def _validate_continuous(self, label):
        if self.discrete_steps is not None or self.categories is not None:
            raise ValueError(f"{label}: a continuous parameter cannot have discrete_steps or categories.")
        if self.weights is not None:
            raise ValueError(f"{label}: weights are for discrete and categorical parameters; use a prior instead.")

        self._set(lower=-math.inf if self.lower is None else float(self.lower))
        self._set(upper=math.inf if self.upper is None else float(self.upper))
        if math.isnan(self.lower) or math.isnan(self.upper):
            raise ValueError(f"{label}: bounds cannot be NaN.")
        if not self.lower < self.upper:
            raise ValueError(
                f"{label}: lower bound ({self.lower}) must be below the upper bound ({self.upper}). "
                "For a fixed value use a discrete parameter with a single step."
            )
        if self.log_space and not self.lower > 0:
            raise ValueError(
                f"{label}: log_space=True needs a positive lower bound given in linear units "
                f"(got lower={self.lower}). For example, for 1e-4 <= x <= 1e-1 pass "
                "lower=1e-4, upper=1e-1, not -4 and -1."
            )

        spec = self._prior_spec()
        spec.check_kwargs(self.prior_kwargs, label)
        self._run_prior_check(spec, label)

    def _validate_discrete(self, label):
        if self.discrete_steps is None:
            raise ValueError(f"{label}: a discrete parameter needs discrete_steps.")
        if self.categories is not None:
            raise ValueError(f"{label}: a discrete parameter cannot also have categories.")

        steps, order, has_duplicates = self._sort_steps(self.discrete_steps, label)
        if has_duplicates:
            if self.weights is not None:
                raise ValueError(f"{label}: discrete_steps has duplicate values, so the weights are ambiguous.")
            warnings.warn(f"{label}: duplicate values removed from discrete_steps.", UserWarning)
            steps = np.unique(steps)
        self._set(discrete_steps=steps)
        self._set(_step_list=tuple(steps.tolist()))
        self._set(lower=float(steps[0]), upper=float(steps[-1]))
        if self.log_space and self.lower <= 0:
            raise ValueError(f"{label}: log_space=True needs positive discrete_steps in linear units.")
        log_widths_spacing = self._discrete_widths(steps)
        self._set(_log_widths_spacing=log_widths_spacing)
        # Default probabilities: the fraction of the range (in the parameter's
        # spacing) that snaps to each step.
        self._set(_uniform_log_probs=log_widths_spacing - _logsumexp(log_widths_spacing))

        if self.weights is not None:
            if self.prior is not None:
                raise ValueError(f"{label}: give weights or a prior, not both.")
            self._set(weights=self._clean_weights(self.weights, steps, order, label, numeric_keys=True))
            with np.errstate(divide="ignore"):
                self._set(_log_probs=np.log(self.weights))
        elif self.prior is not None:
            spec = self._prior_spec()
            spec.check_kwargs(self.prior_kwargs, label)
            if steps.size == 1:
                self._set(_log_probs=np.zeros(1))
            else:
                self._run_prior_check(spec, label)
                # probability of a step = density at the step, per unit of the parameter's
                # spacing, x width of its region in that spacing (exact for priors that are
                # uniform in the spacing). The prior is a density in x; per ln x it gains ln x.
                log_density = spec.log_density(steps, spec.call_kwargs(self.lower, self.upper, self.prior_kwargs), label)
                if self.log_space:
                    log_density = log_density + np.log(steps)
                log_mass = log_density + log_widths_spacing
                norm = _logsumexp(log_mass)
                if norm == -math.inf:
                    raise ValueError(f"{label}: the prior gives zero probability to every step.")
                self._set(_log_probs=log_mass - norm)
        else:
            self._set(_log_probs=self._uniform_log_probs.copy())

    def _validate_categorical(self, label):
        if self.categories is None:
            raise ValueError(f"{label}: a categorical parameter needs categories.")
        if self.discrete_steps is not None:
            raise ValueError(f"{label}: a categorical parameter cannot also have discrete_steps.")
        if self.lower is not None or self.upper is not None:
            raise ValueError(f"{label}: categorical parameters have no bounds.")
        if self.log_space:
            raise ValueError(f"{label}: log_space does not apply to categorical parameters.")
        if self.prior is not None:
            raise ValueError(f"{label}: categorical parameters take weights=..., not a prior.")

        raw = self.categories.tolist() if isinstance(self.categories, np.ndarray) else list(self.categories)
        if not raw:
            raise ValueError(f"{label}: categories is empty.")
        labels = []
        for value in raw:
            if isinstance(value, np.generic):
                value = value.item()
            if _label_family(value) is None:
                raise TypeError(f"{label}: category labels must be str, bool, int or float (got {value!r}).")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{label}: category labels must be finite.")
            labels.append(value)
        families = {_label_family(v) for v in labels}
        if len(families) > 1:
            raise TypeError(f"{label}: category labels must all be the same type (got {sorted(families)}).")

        unique = list(dict.fromkeys(labels))  # keeps first occurrence, in order
        if len(unique) < len(labels):
            if self.weights is not None:
                raise ValueError(f"{label}: categories has duplicate labels, so the weights are ambiguous.")
            warnings.warn(f"{label}: duplicate labels removed from categories.", UserWarning)

        self._set(categories=tuple(unique))
        self._set(_category_family=families.pop())
        self._set(_category_lookup={value: index for index, value in enumerate(unique)})
        self._set(_category_sorted=None)
        if self._category_family in ("str", "number"):
            labels_array = np.array(unique)
            order = np.argsort(labels_array, kind="stable")
            self._set(_category_sorted=(labels_array[order], order))

        if self.weights is not None:
            self._set(weights=self._clean_weights(self.weights, unique, None, label, numeric_keys=False))
            with np.errstate(divide="ignore"):
                self._set(_log_probs=np.log(self.weights))
        else:
            self._set(_log_probs=np.full(len(unique), -math.log(len(unique))))
        self._set(_uniform_log_probs=np.full(len(unique), -math.log(len(unique))))

    @staticmethod
    def _sort_steps(steps, label):
        """Steps as a sorted float array, the sorting order, and whether there are duplicates."""
        array = np.asarray(steps)
        if array.dtype.kind not in "iuf":
            raise TypeError(
                f"{label}: discrete_steps must be numbers (got dtype {array.dtype}). "
                "For labels, use categories=[...] instead."
            )
        array = array.astype(float).ravel()
        if array.size == 0:
            raise ValueError(f"{label}: discrete_steps is empty.")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{label}: discrete_steps must be finite.")
        order = np.argsort(array, kind="stable")
        ordered = array[order]
        has_duplicates = bool(np.any(ordered[1:] == ordered[:-1]))
        return ordered, order, has_duplicates

    def _discrete_widths(self, steps: np.ndarray) -> np.ndarray:
        """
        ln of each step's region width in the parameter's own spacing (x
        units, or ln x units when log_space is True). A step's region is the
        set of values that snap to it: it is bounded by the midpoints between
        neighbouring steps (geometric midpoints when log_space is True) and by
        the end steps. A single step has no region; 0 is returned.
        """
        if steps.size == 1:
            return np.zeros(1)
        position = np.log(steps) if self.log_space else steps
        edges = np.concatenate([position[:1], (position[1:] + position[:-1]) / 2, position[-1:]])
        return np.log(np.diff(edges))

    @staticmethod
    def _clean_weights(weights, values, order, label, numeric_keys):
        """Weights aligned with values (after sorting by order) and normalised to sum to 1."""
        values = list(values)
        if isinstance(weights, dict):
            mapping = {(float(k) if numeric_keys else k): w for k, w in weights.items()}
            missing = [v for v in values if v not in mapping]
            extra = [k for k in mapping if k not in set(values)]
            if missing or extra:
                raise ValueError(f"{label}: weights dict does not match the values (missing {missing}, extra {extra}).")
            w = np.array([mapping[v] for v in values], dtype=float)
        else:
            w = np.array(weights, dtype=float).ravel()  # a copy, so the caller's array is untouched
            if w.size != len(values):
                raise ValueError(f"{label}: got {w.size} weights for {len(values)} values.")
            if order is not None:
                w = w[order]
        if not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError(f"{label}: weights must be finite, non-negative and not all zero.")
        total = w.sum()
        # Already-normalised weights (e.g. read back from a file) are kept as
        # they are, so saving and loading does not change them in the last digit.
        return w if abs(total - 1.0) <= 1e-12 else w / total

    def _run_prior_check(self, spec, label):
        if spec.check is not None:
            try:
                spec.check(self.lower, self.upper, **self.prior_kwargs)
            except ValueError as error:
                raise ValueError(f"{label}: {error}") from None

    # ------------------------------------------------------------------
    # Kind helpers
    # ------------------------------------------------------------------

    @property
    def is_continuous(self) -> bool:
        return self.kind == "continuous"

    @property
    def is_discrete(self) -> bool:
        return self.kind == "discrete"

    @property
    def is_categorical(self) -> bool:
        return self.kind == "categorical"

    @property
    def num_values(self) -> Optional[int]:
        """Number of steps or categories (None for continuous parameters)."""
        if self.is_discrete:
            return int(self.discrete_steps.size)
        if self.is_categorical:
            return len(self.categories)
        return None

    def _require_kind(self, *kinds, purpose):
        if self.kind not in kinds:
            if self.kind is None:
                raise ValueError(f"Parameter '{self.name}' has no bounds, steps or categories yet.")
            raise TypeError(f"Parameter '{self.name}': {purpose} is not available for {self.kind} parameters.")

    # ------------------------------------------------------------------
    # Priors
    # ------------------------------------------------------------------

    def _build_prior_spec(self) -> PriorSpec:
        """Work out the PriorSpec once, on construction (continuous default applies)."""
        prior = self.prior
        if prior is None:
            return self._default_spec()
        if isinstance(prior, str):
            return get_prior(prior)
        if callable(prior):
            try:
                return _make_spec("custom", prior, vectorized=self.vectorized_prior)
            except TypeError as error:
                raise TypeError(f"Parameter '{self.name}': {error}") from None
        raise TypeError(f"Parameter '{self.name}': prior must be a name, a callable or None (got {prior!r}).")

    def _default_spec(self) -> PriorSpec:
        """Uniform in the parameter's own spacing: log-uniform if log_space, else uniform."""
        return get_prior("log-uniform" if self.log_space else "uniform")

    def _prior_spec(self) -> PriorSpec:
        """The PriorSpec for this parameter's prior."""
        return self._spec

    @property
    def prior_name(self) -> str:
        """
        Name of the effective prior: a registry name or 'custom' for
        continuous parameters (and discrete ones with a prior), 'weights' or
        'uniform' for discrete/categorical ones without a prior.
        """
        if self.kind in ("discrete", "categorical") and self.prior is None:
            return "weights" if self.weights is not None else "uniform"
        return self._prior_spec().name

    def in_bounds(self, x):
        """
        True where x lies within [lower, upper] (continuous and discrete).
        NaN is never in bounds. Categorical parameters have no bounds; use
        contains().
        """
        self._require_kind("continuous", "discrete", purpose="in_bounds")
        x = np.asarray(x, dtype=float)
        result = (x >= self.lower) & (x <= self.upper)
        return bool(result) if result.ndim == 0 else result

    def contains(self, x):
        """
        True where x is an allowed value: within the bounds (continuous), equal
        to a step up to a relative tolerance of 1e-9 (discrete), or one of
        the labels (categorical).

        Returns
        -------
        bool or numpy.ndarray of bool
        """
        self._require_kind(*KINDS, purpose="contains")
        if self.is_continuous:
            return self.in_bounds(x)
        if self.is_discrete:
            result = self._match_steps(np.asarray(x, dtype=float))[1]
        else:
            result = self._category_indices(x) >= 0
        return bool(result) if result.ndim == 0 else result

    def log_prior(self, x, uniform_override=False):
        """
        Normalised ln prior at x: for continuous and discrete parameters an ln
        density per unit of the parameter's own spacing (per unit of x, or per
        unit of ln x when log_space is True); for categorical ones an ln
        probability.

        Measuring the density in each parameter's spacing makes it the right
        target for a sampler that moves in that spacing (in log-scaled
        physical values, or in the unit box, which is each spacing rescaled
        to [0, 1]). Priors themselves are defined as densities in x; for a
        log-spaced parameter the result includes the change-of-variables term
        ln x. With a prior that is uniform in the parameter's spacing (the
        default, or uniform_override=True) the result is constant over the
        allowed range.

        Values outside the bounds (continuous and discrete), NaN, and unknown
        labels give -inf.

        A discrete value inside the bounds belongs to its nearest step's
        region (the values that snap() moves to that step). The density there
        is the step's probability spread evenly over its region in the
        parameter's spacing, so a sampler moving continuously visits each step
        with exactly its probability. Use probabilities() for the steps'
        probabilities themselves.

        Works on a single value or on an array of any shape; the output has
        the same shape as the input (a plain float for a single value).

        Parameters
        ----------
        x : float, label or array-like
            Value(s) in linear (physical) units, or labels.
        uniform_override : bool, optional
            If True, ignore the configured prior and use one that is uniform
            in the parameter's own spacing: log-uniform for continuous
            parameters with log_space=True, flat for other continuous
            parameters, region-width probabilities for discrete ones (as
            the default above), and equal probability per category for
            categorical ones. The allowed values are unchanged.

        Returns
        -------
        float or numpy.ndarray
        """
        self._require_kind(*KINDS, purpose="log_prior")

        if self.is_continuous:
            spec = self._default_spec() if uniform_override else self._prior_spec()
            kwargs = {} if uniform_override else self.prior_kwargs

            # Fast path for a single number (e.g. one MCMC step).
            if spec.scalar_func is not None and isinstance(x, (float, int)):
                if not self.lower <= x <= self.upper:  # also False for NaN
                    return -math.inf
                value = float(spec.scalar_func(x, self.lower, self.upper, **kwargs))
                return value + math.log(x) if self.log_space else value

            x = np.asarray(x, dtype=float)
            call_kwargs = self._default_call_kwargs if uniform_override else self._call_kwargs
            with np.errstate(invalid="ignore"):
                inside = (x >= self.lower) & (x <= self.upper)  # False for NaN

            if spec.trusted:
                # Built-in prior: evaluate the whole column, then discard what is out of bounds.
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    values = spec.func(x, **call_kwargs)
                    if self.log_space:
                        values = values + np.log(x)
                out = np.where(inside, values, -np.inf)
            else:
                # User prior: only ever called on in-bounds values, and its output checked.
                out = np.full(x.shape, -np.inf)
                if inside.any():
                    xin = x[inside]
                    values = spec.log_density(xin, call_kwargs, f"Parameter '{self.name}'")
                    out[inside] = values + np.log(xin) if self.log_space else values
            return float(out) if out.ndim == 0 else out

        n = self.num_values
        log_probs = self._uniform_log_probs if uniform_override else self._log_probs
        spread = self.is_discrete and n > 1  # a single step has no region to spread over

        # Fast path for a single value.
        if not isinstance(x, (list, tuple, np.ndarray)):
            if self.is_discrete:
                index = self._nearest_one_step(x)
            else:
                index = self._category_index_of(x)
            if index < 0:
                return -math.inf
            value = float(log_probs[index])
            return value - float(self._log_widths_spacing[index]) if spread else value

        if self.is_discrete:
            x = np.asarray(x, dtype=float)
            lower, upper = self._discrete_range
            allowed = (x >= lower) & (x <= upper)  # False for NaN
            index = self._nearest_step_index(x)
            values = log_probs[index] - self._log_widths_spacing[index] if spread else log_probs[index]
        else:
            index = self._category_indices(x)
            allowed = index >= 0
            values = log_probs[np.maximum(index, 0)]
        out = np.where(allowed, values, -np.inf)
        return float(out) if out.ndim == 0 else out

    def probabilities(self, uniform_override=False) -> np.ndarray:
        """
        Probability of each step (discrete) or category (categorical), aligned
        with discrete_steps / categories and summing to 1.

        For discrete parameters log_prior is a density (probability per unit
        of the parameter's spacing), so these are the quantities to use when working over the steps
        directly: summing or averaging over them, drawing steps by their
        prior, or reporting the prior.

        Parameters
        ----------
        uniform_override : bool, optional
            If True, the probabilities of the uniform prior (region widths for
            discrete parameters, equal for categorical ones).

        Returns
        -------
        read-only numpy.ndarray
        """
        self._require_kind("discrete", "categorical", purpose="probabilities")
        return _read_only(np.exp(self._uniform_log_probs if uniform_override else self._log_probs))

    # ------------------------------------------------------------------
    # Discrete / categorical lookups
    # ------------------------------------------------------------------

    def _nearest_step_index(self, x: np.ndarray) -> np.ndarray:
        """Index of the nearest discrete step for each value (NaN handled by callers)."""
        steps = self.discrete_steps
        if steps.size == 1:
            return np.zeros(x.shape, dtype=int)
        if self.log_space:
            # distance measured in log space; values <= 0 go to the smallest step
            with np.errstate(divide="ignore", invalid="ignore"):
                xs = np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), -np.inf)
            ss = np.log(steps)
        else:
            xs, ss = x, steps
        index = np.clip(np.searchsorted(ss, xs), 1, steps.size - 1)
        left, right = ss[index - 1], ss[index]
        return np.where(xs - left <= right - xs, index - 1, index)  # ties go to the lower step

    @property
    def _discrete_range(self):
        """
        The bounds a discrete value may lie within: the end steps, widened by
        the same tiny tolerance contains() uses, so float noise such as
        0.1 + 0.2 = 0.30000000000000004 still counts as the top step 0.3.
        """
        return (
            self.lower - _STEP_RTOL * max(1.0, abs(self.lower)),
            self.upper + _STEP_RTOL * max(1.0, abs(self.upper)),
        )

    def _match_steps(self, x: np.ndarray):
        """(nearest step index, whether x equals that step within tolerance)."""
        index = self._nearest_step_index(x)
        nearest = self.discrete_steps[index]
        with np.errstate(invalid="ignore"):
            exact = np.abs(x - nearest) <= _STEP_RTOL * np.maximum(1.0, np.abs(nearest))
        return index, exact

    def _nearest_one_step(self, x) -> int:
        """
        Index of the step nearest to a single value inside the bounds (the
        same rule as snap: log distance when log_space, ties to the lower
        step), or -1 if the value is outside the bounds, NaN or not a number.
        """
        try:
            x = float(x)
        except (TypeError, ValueError):
            return -1
        lower, upper = self._discrete_range
        if not lower <= x <= upper:  # also False for NaN
            return -1
        steps = self._step_list
        i = bisect.bisect_left(steps, x)
        if i == 0:
            return 0
        if i == len(steps):
            return len(steps) - 1
        left, right = steps[i - 1], steps[i]
        if self.log_space:
            to_left, to_right = math.log(x) - math.log(left), math.log(right) - math.log(x)
        else:
            to_left, to_right = x - left, right - x
        return i - 1 if to_left <= to_right else i

    def _category_index_of(self, value) -> int:
        """Index of a single label in categories, or -1."""
        if isinstance(value, np.generic):
            value = value.item()
        if _label_family(value) != self._category_family:
            return -1
        return self._category_lookup.get(value, -1)

    def _category_indices(self, x) -> np.ndarray:
        """Index of each label in categories, or -1 for anything that is not a category."""
        # Vectorised lookup for NumPy arrays of strings or numbers: binary
        # search in the sorted labels. Only for arrays, because np.asarray on
        # a mixed list would silently turn numbers into strings.
        family = self._category_family
        kind = x.dtype.kind if isinstance(x, np.ndarray) else None
        if self._category_sorted is not None and (
            (family == "str" and kind == "U") or (family == "number" and kind is not None and kind in "iuf")
        ):
            values = x
            sorted_labels, order = self._category_sorted
            position = np.clip(np.searchsorted(sorted_labels, values), 0, len(order) - 1)
            found = sorted_labels[position] == values
            return np.where(found, order[position], -1)

        # General case (bools, mixed objects): one dictionary lookup per value.
        values = np.asarray(x, dtype=object)
        flat = np.fromiter((self._category_index_of(v) for v in values.ravel()), dtype=int, count=values.size)
        return flat.reshape(values.shape)

    def _values_array(self) -> np.ndarray:
        """Steps, or categories as a typed array (str, bool or numeric dtype)."""
        if self.is_discrete:
            return self.discrete_steps
        return np.array(self.categories)

    @staticmethod
    def _scalar_or_array(out):
        """Plain Python value for a single result, array otherwise."""
        if isinstance(out, np.ndarray):
            if out.ndim:
                return out
            out = out[()]
        return out.item() if isinstance(out, np.generic) else out

    def to_index(self, x):
        """
        Position of each value in discrete_steps (values between steps are
        snapped first) or in categories.

        Raises
        ------
        ValueError
            For NaN (discrete) or unknown labels (categorical).
        """
        self._require_kind("discrete", "categorical", purpose="to_index")
        if self.is_discrete:
            x = np.asarray(x, dtype=float)
            if np.any(np.isnan(x)):
                raise ValueError(f"Parameter '{self.name}': cannot index NaN.")
            index = self._nearest_step_index(x)
        else:
            index = self._category_indices(x)
            if np.any(index < 0):
                unknown = np.asarray(x, dtype=object)[index < 0] if index.ndim else x
                raise ValueError(f"Parameter '{self.name}': unknown categories {unknown!r}; expected one of {self.categories}.")
        return int(index) if index.ndim == 0 else index

    def from_index(self, index):
        """Step or label at each index (0 .. num_values - 1)."""
        self._require_kind("discrete", "categorical", purpose="from_index")
        index = np.asarray(index)
        if index.dtype.kind not in "iu" or np.any(index < 0) or np.any(index >= self.num_values):
            raise ValueError(f"Parameter '{self.name}': indices must be integers in [0, {self.num_values}).")
        return self._scalar_or_array(self._values_array()[index])

    def one_hot(self, x) -> np.ndarray:
        """
        One-hot encoding, shape x.shape + (num_values,). The usual way to give
        a categorical parameter to an ML model.
        """
        index = np.asarray(self.to_index(x))
        return np.eye(self.num_values)[index]

    def from_one_hot(self, encoded):
        """
        Value(s) from one-hot vectors or per-category probabilities (the
        largest entry along the last axis wins).
        """
        self._require_kind("discrete", "categorical", purpose="from_one_hot")
        encoded = np.asarray(encoded, dtype=float)
        if encoded.shape[-1] != self.num_values:
            raise ValueError(f"Parameter '{self.name}': last axis must have length {self.num_values}.")
        return self.from_index(np.argmax(encoded, axis=-1))

    # ------------------------------------------------------------------
    # Grids, snapping and unit mapping
    # ------------------------------------------------------------------

    def _require_finite_bounds(self, purpose):
        if not (np.isfinite(self.lower) and np.isfinite(self.upper)):
            raise ValueError(
                f"Parameter '{self.name}': {purpose} needs finite lower and upper bounds "
                "(a prior-CDF mapping for infinite ranges is not implemented yet)."
            )

    def generate_grid(self, steps=10):
        """
        Continuous: evenly spaced values between the bounds (geometric when
        log_space is True). Discrete: a copy of discrete_steps. Categorical:
        a copy of categories.

        Parameters
        ----------
        steps : int, optional
            Number of grid points for continuous parameters. Default 10.
        """
        self._require_kind(*KINDS, purpose="generate_grid")
        if self.is_discrete:
            return self.discrete_steps.copy()
        if self.is_categorical:
            return list(self.categories)
        self._require_finite_bounds("a grid")
        if self.log_space:
            return np.geomspace(self.lower, self.upper, steps)
        return np.linspace(self.lower, self.upper, steps)

    def snap(self, x):
        """
        Move value(s) to the nearest allowed value.

        Discrete: the nearest step (measured in log space when log_space is
        True; ties go to the lower step). Continuous: clipped to the bounds.
        NaN stays NaN. Categorical labels have no distance, so there is
        nothing to snap to; use contains() to check labels.

        Returns
        -------
        float or numpy.ndarray
            Same shape as x.
        """
        self._require_kind("continuous", "discrete", purpose="snap")
        x = np.asarray(x, dtype=float)
        if self.is_discrete:
            out = np.where(np.isnan(x), np.nan, self.discrete_steps[self._nearest_step_index(x)])
        else:
            out = np.clip(x, self.lower, self.upper)
        return float(out) if out.ndim == 0 else out

    def to_unit(self, x):
        """
        Map value(s) to [0, 1].

        Continuous: linear position between the bounds (log position when
        log_space is True); values outside the bounds map outside [0, 1].
        Discrete: the value is snapped to its nearest step, and the step's
        position between the end steps is returned the same way, so the real
        spacing of the steps is kept. A single-step parameter maps to 0.5.
        Categorical: the centre of the label's bin, (k + 0.5) / n for label k
        of n; unknown labels raise ValueError. NaN stays NaN.

        Note that for categorical parameters the position only reflects the
        order of ``categories``, which has no meaning. Use one_hot() for ML
        inputs.
        """
        self._require_kind(*KINDS, purpose="to_unit")
        if self.is_continuous:
            self._require_finite_bounds("unit mapping")
            out = self._position(np.asarray(x, dtype=float))
        elif self.is_discrete:
            x = np.asarray(x, dtype=float)
            snapped = np.where(np.isnan(x), np.nan, self.discrete_steps[self._nearest_step_index(x)])
            out = self._position(snapped)
        else:
            out = (np.asarray(self.to_index(x)) + 0.5) / self.num_values
        return float(out) if out.ndim == 0 else out

    def from_unit(self, u):
        """
        Map value(s) in [0, 1] back to the parameter's values; the inverse of
        to_unit.

        Continuous: linear (or geometric, when log_space is True)
        interpolation between the bounds; 0 and 1 give the bounds exactly.
        Discrete: the same interpolation between the end steps, then snapped
        to the nearest step. Uniformly distributed u therefore selects each
        step with its region-width probability (the default prior).
        Categorical: [0, 1] is split into n equal-width bins, one per label,
        so uniformly distributed u selects every label equally often.

        Raises
        ------
        ValueError
            If any value is outside [0, 1] or NaN.
        """
        self._require_kind(*KINDS, purpose="from_unit")
        u = np.asarray(u, dtype=float)
        if not np.all((u >= 0) & (u <= 1)):
            raise ValueError(f"Parameter '{self.name}': from_unit needs values in [0, 1].")
        if self.is_categorical:
            n = self.num_values
            return self.from_index(np.minimum((u * n).astype(int), n - 1))
        if self.is_discrete:
            return self.snap(self._from_position(u))
        self._require_finite_bounds("unit mapping")
        out = self._from_position(u)
        return float(out) if out.ndim == 0 else out

    def _position(self, x: np.ndarray) -> np.ndarray:
        """Position of numeric values between lower and upper (log position when log_space)."""
        if self.upper == self.lower:  # a single-step discrete parameter
            return np.where(np.isnan(x), np.nan, 0.5)
        if self.log_space:
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log(x / self.lower) / math.log(self.upper / self.lower)
        return (x - self.lower) / (self.upper - self.lower)

    def _from_position(self, u: np.ndarray) -> np.ndarray:
        """Inverse of _position; 0 and 1 give the bounds exactly."""
        if self.upper == self.lower:
            return np.full(u.shape, self.lower)
        if self.log_space:
            out = self.lower * (self.upper / self.lower) ** u
        else:
            out = self.lower + u * (self.upper - self.lower)
        return np.where(u == 0, self.lower, np.where(u == 1, self.upper, out))

    # ------------------------------------------------------------------
    # Equality and display
    # ------------------------------------------------------------------

    def __eq__(self, other):
        if not isinstance(other, Parameter):
            return NotImplemented
        for f in fields(self):
            if not f.compare:
                continue
            a, b = getattr(self, f.name), getattr(other, f.name)
            if f.name in ("discrete_steps", "weights"):
                if (a is None) != (b is None) or (a is not None and not np.array_equal(a, b)):
                    return False
            elif a != b:
                return False
        return True

    def describe_prior(self) -> str:
        """Short human-readable description of the effective prior."""
        name = self.prior_name
        if self.kind in ("discrete", "categorical") and self.prior is None:
            if name == "weights":
                return "weights per step" if self.is_discrete else "weights per category"
            if self.is_discrete:
                space = "log space" if self.log_space else "linear space"
                return f"uniform over the range in {space} (each step weighted by the width of its region)"
            return "uniform over categories"
        if name == "custom":
            text = f"custom ({getattr(self.prior, '__module__', '?')}.{getattr(self.prior, '__qualname__', repr(self.prior))})"
        else:
            details = ", ".join(f"{k}={v}" for k, v in self.prior_kwargs.items())
            if self.is_continuous and name == "gaussian":
                details += ", truncated to bounds"
            if self.is_continuous and name == "log-uniform":
                details = "bounds in linear units" + (", default for log_space" if self.prior is None else "")
            text = f"{name} ({details})" if details else name
        return (f"{text}, evaluated at the steps, times each step's region width, normalised"
                if self.is_discrete else text)

    def __str__(self):
        lines = [f"Parameter Name: {self.name}", f"Parameter Kind: {self.kind}"]
        if self.is_categorical:
            lines.append(f"Parameter Categories: {list(self.categories)}")
        else:
            lines += [
                f"Parameter Lower: {self.lower}",
                f"Parameter Upper: {self.upper}",
                f"Parameter Log Spacing: {self.log_space}",
            ]
        if self.is_discrete:
            lines.append(f"Parameter Steps: {self.discrete_steps.tolist()}")
        if self.kind is not None:
            lines.append(f"Parameter Prior: {self.describe_prior()}")
        if self.weights is not None:
            lines.append(f"Parameter Weights: {np.round(self.weights, 6).tolist()}")
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------
    # Serialisation (JSON)
    # ------------------------------------------------------------------

    def _to_dict(self) -> dict:
        """Plain-JSON representation of the Parameter."""
        data = {
            "format_version": FORMAT_VERSION,
            "name": self.name,
            "kind": self.kind,
            "lower": self.lower,
            "upper": self.upper,
            "discrete_steps": None if self.discrete_steps is None else self.discrete_steps.tolist(),
            "categories": None if self.categories is None else list(self.categories),
            "log_space": self.log_space,
            "prior": self.prior,
            "prior_kwargs": dict(self.prior_kwargs),
            "weights": None if self.weights is None else np.asarray(self.weights).tolist(),
            "vectorized_prior": self.vectorized_prior,
        }
        if callable(self.prior):
            module = getattr(self.prior, "__module__", None)
            qualname = getattr(self.prior, "__qualname__", None)
            data["prior"] = "custom"
            data["prior_module"] = module
            data["prior_qualname"] = qualname
            if module is None or qualname is None or "<" in qualname:
                warnings.warn(
                    f"Parameter '{self.name}': custom prior {self.prior!r} is a lambda, nested function or "
                    "callable object and cannot be restored when loading. Register it in "
                    "parameter_priors.py instead.",
                    UserWarning,
                )
            elif module == "__main__":
                warnings.warn(
                    f"Parameter '{self.name}': custom prior '{qualname}' is defined in __main__ and can only "
                    "be restored from that same script. Register it in parameter_priors.py instead.",
                    UserWarning,
                )
        return data

    @classmethod
    def _from_dict(cls, data: dict, strict: bool = True) -> "Parameter":
        """
        Rebuild a Parameter from the dictionary written by _to_dict.

        If the prior cannot be found (an unregistered name, or a custom
        function that cannot be imported), strict=True raises ValueError and
        strict=False warns and falls back to the default prior.
        """
        data = dict(data)
        version = data.pop("format_version", None)
        if version != FORMAT_VERSION:
            raise ValueError(
                f"Unsupported parameter format_version {version!r} (expected {FORMAT_VERSION})."
            )

        prior = data.pop("prior", None)
        module = data.pop("prior_module", None)
        qualname = data.pop("prior_qualname", None)
        problem = None

        if prior == "custom":
            try:
                obj = importlib.import_module(module)
                for attr in qualname.split("."):
                    obj = getattr(obj, attr)
                prior = obj
            except Exception as error:
                problem = f"could not import custom prior '{qualname}' from '{module}' ({error})"
        elif isinstance(prior, str):
            try:
                get_prior(prior)
            except KeyError:
                problem = f"prior '{prior}' is not registered (register it in parameter_priors.py)"

        if problem:
            if strict:
                raise ValueError(f"Parameter '{data.get('name')}': {problem}.")
            warnings.warn(f"Parameter '{data.get('name')}': {problem}; using the default prior instead.", UserWarning)
            prior, data["prior_kwargs"] = None, {}

        known = {f.name for f in fields(cls) if f.init}
        unknown = set(data) - known
        if unknown:
            warnings.warn(f"Ignoring unknown keys in parameter data: {sorted(unknown)}", UserWarning)
        return cls(prior=prior, **{k: v for k, v in data.items() if k in known})

    def save_parameter(self, path=None) -> str:
        """
        Save the Parameter as JSON.

        Parameters
        ----------
        path : str or path-like, optional
            File to write, or an existing directory (the file is then named
            ``<name>.param``). Defaults to ``<name>.param`` in the current
            directory.

        Returns
        -------
        str
            Path of the written file.
        """
        if not self.name:
            raise ValueError("Cannot save a Parameter without a name.")
        target = os.fspath(path) if path is not None else f"{self.name}.param"
        if os.path.isdir(target):
            target = os.path.join(target, f"{self.name}.param")
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self._to_dict(), f, indent=2)
        return target

    @classmethod
    def read_parameter(cls, file_path, strict: bool = True) -> "Parameter":
        """
        Load a Parameter from a JSON file written by save_parameter.

        Parameters
        ----------
        file_path : str or path-like
            Path to the .param file.
        strict : bool, optional
            If True (default), raise ValueError when the prior cannot be
            restored; if False, warn and use the default prior.

        Raises
        ------
        ValueError
            If the file is not a JSON parameter file, or the prior cannot be
            restored.
        """
        file_path = os.fspath(file_path)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"'{file_path}' is not a JSON parameter file.") from error
        return cls._from_dict(data, strict=strict)
