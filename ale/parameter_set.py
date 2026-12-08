#!/usr/bin/env python3
"""
ParameterSet: an ordered, immutable group of Parameters with actions that
apply to all of them at once.

A ParameterSet holds Parameter objects and nothing else; it never stores
parameter values. Its group actions take values as a 2-D array of shape
(n_points, n_parameters), where column j belongs to the j-th Parameter
(``ps.names`` gives the column order). A 1-D array of length n_parameters is a
single point.

* Sets of only continuous and discrete parameters use plain float arrays.
* Sets containing categorical parameters use object arrays, with the labels
  themselves in the categorical columns, e.g. ``[[1.3, "basic"], ...]``.

The unit-box form (``to_unit``/``from_unit`` and the samplers' raw draws) is
always a float array with values in [0, 1].

``log_prior`` is the joint ln prior density per unit of each parameter's own
spacing (ln x for log-spaced parameters, x otherwise), which is the right
target for a sampler that walks every parameter in its own spacing, whether in
log-scaled physical values or in the unit box. ``encode`` gives a numeric feature matrix (unit-scaled numeric columns plus
one-hot categorical columns) for a network that takes categorical inputs, and
``combination_mask`` picks out the rows of one categorical combination.

A ParameterSet cannot be changed once created. Methods such as
``with_parameter``, ``without`` and ``subset`` return new sets
"""

from __future__ import annotations

import itertools
import json
import math
import os
from typing import Iterable, Optional, Sequence, Union

import numpy as np

from .parameter import Parameter

FORMAT_VERSION = 1
_SAMPLING_METHODS = ("random", "lhs", "sobol", "halton")


class ParameterSet:
    """
    An ordered, immutable group of Parameters.

    Parameters
    ----------
    parameters : iterable of Parameter
        The parameters, in column order. Names must be unique and set.

    Examples
    --------
    >>> ps = ParameterSet([Parameter("mass", 0.7, 2.25),
    ...                    Parameter("Z", 1e-4, 1e-2, log_space=True)])
    >>> ps.names
    ('mass', 'Z')
    >>> ps.log_prior(np.array([[1.3, 1e-3], [2.0, 5e-3]]))   # one value per row
    """

    __slots__ = ("_parameters", "_index")

    def __init__(self, parameters: Iterable[Parameter] = ()):
        params = tuple(parameters)
        for p in params:
            if not isinstance(p, Parameter):
                raise TypeError(f"ParameterSet holds Parameter objects (got {type(p).__name__}).")
            if not isinstance(p.name, str) or not p.name:
                raise ValueError(f"Every Parameter in a set needs a name (got {p.name!r}).")
            if p.kind is None:
                raise ValueError(f"Parameter '{p.name}' has no bounds, steps or categories.")
        names = [p.name for p in params]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"Parameter names must be unique; duplicated: {duplicates}.")
        object.__setattr__(self, "_parameters", params)
        object.__setattr__(self, "_index", {name: i for i, name in enumerate(names)})

    def __setattr__(self, name, value):
        raise AttributeError("ParameterSet cannot be changed; use with_parameter, without or subset.")

    def __delattr__(self, name):
        raise AttributeError("ParameterSet cannot be changed; use with_parameter, without or subset.")

    def __reduce__(self):
        # copy / deepcopy / pickle by rebuilding through the constructor
        return (ParameterSet, (self._parameters,))

    # ------------------------------------------------------------------
    # Collection behaviour
    # ------------------------------------------------------------------

    @property
    def parameters(self) -> tuple:
        """The Parameters, in column order."""
        return self._parameters

    @property
    def names(self) -> tuple:
        """Parameter names, in column order."""
        return tuple(self._index)

    @property
    def kinds(self) -> tuple:
        """Each parameter's kind, in column order."""
        return tuple(p.kind for p in self._parameters)

    @property
    def is_numeric(self) -> bool:
        """True if no parameter is categorical, so values fit in a float array."""
        return not any(p.is_categorical for p in self._parameters)

    def __len__(self):
        return len(self._parameters)

    def __iter__(self):
        return iter(self._parameters)

    def __contains__(self, item):
        if isinstance(item, Parameter):
            return item.name in self._index and self[item.name] == item
        return item in self._index

    def __getitem__(self, key):
        """``ps["mass"]`` or ``ps[0]`` give a Parameter; ``ps[1:3]`` gives a ParameterSet."""
        if isinstance(key, str):
            try:
                return self._parameters[self._index[key]]
            except KeyError:
                raise KeyError(f"No parameter named '{key}'; parameters are {list(self.names)}.") from None
        if isinstance(key, slice):
            return ParameterSet(self._parameters[key])
        if isinstance(key, (int, np.integer)):
            return self._parameters[key]
        raise TypeError(f"Index a ParameterSet with a name, an integer or a slice (got {type(key).__name__}).")

    def index(self, name: str) -> int:
        """Column of the named parameter."""
        try:
            return self._index[name]
        except KeyError:
            raise KeyError(f"No parameter named '{name}'; parameters are {list(self.names)}.") from None

    def column_indices(self, names: Iterable[str]) -> np.ndarray:
        """Columns of several named parameters, in the order given."""
        return np.array([self.index(n) for n in names], dtype=int)

    def __eq__(self, other):
        if not isinstance(other, ParameterSet):
            return NotImplemented
        return self._parameters == other._parameters

    def __hash__(self):
        return hash(self._parameters)

    def __repr__(self):
        return f"ParameterSet({list(self._parameters)!r})"

    def __str__(self):
        return "\n".join(str(p) for p in self._parameters)

    # ------------------------------------------------------------------
    # New sets from this one
    # ------------------------------------------------------------------

    def with_parameter(self, parameter: Parameter, replace: bool = False) -> "ParameterSet":
        """
        A new set with ``parameter`` added at the end. If a parameter with the
        same name exists, raise unless ``replace=True``, in which case the new
        one takes the old one's column.
        """
        if parameter.name in self._index:
            if not replace:
                raise ValueError(
                    f"A parameter named '{parameter.name}' is already in the set; pass replace=True to replace it."
                )
            params = list(self._parameters)
            params[self._index[parameter.name]] = parameter
            return ParameterSet(params)
        return ParameterSet(self._parameters + (parameter,))

    def without(self, *names: str) -> "ParameterSet":
        """A new set without the named parameters."""
        missing = [n for n in names if n not in self._index]
        if missing:
            raise KeyError(f"No parameters named {missing}; parameters are {list(self.names)}.")
        return ParameterSet(p for p in self._parameters if p.name not in names)

    def subset(self, names: Iterable[str]) -> "ParameterSet":
        """A new set with only the named parameters, in the order given."""
        return ParameterSet(self[n] for n in names)

    def numeric(self) -> "ParameterSet":
        """The continuous and discrete parameters (e.g. one network's inputs)."""
        return ParameterSet(p for p in self._parameters if not p.is_categorical)

    def continuous(self) -> "ParameterSet":
        """The continuous parameters."""
        return ParameterSet(p for p in self._parameters if p.is_continuous)

    def discrete(self) -> "ParameterSet":
        """The discrete parameters."""
        return ParameterSet(p for p in self._parameters if p.is_discrete)

    def categorical(self) -> "ParameterSet":
        """The categorical parameters."""
        return ParameterSet(p for p in self._parameters if p.is_categorical)

    def combinations(self) -> list:
        """
        Every combination of the categorical parameters' labels, as tuples in
        the categorical parameters' column order. A set without categorical
        parameters has one combination, the empty tuple.
        """
        return list(itertools.product(*(p.categories for p in self._parameters if p.is_categorical)))

    def combination_mask(self, values, combination):
        """
        Which rows of values belong to one combination of categorical labels,
        e.g. to pick out the training data for that combination's network.

        Parameters
        ----------
        values : array-like, shape (n_points, n_parameters) or (n_parameters,)
        combination : tuple or dict
            A tuple of labels in the categorical parameters' column order (as
            returned by combinations()), or a {name: label} dict, which may
            name only some categorical parameters.

        Returns
        -------
        numpy.ndarray of bool, shape (n_points,), or a bool for a single point.

        Raises
        ------
        ValueError
            If the combination has the wrong length or a label that is not one
            of its parameter's categories.
        """
        categorical = [p for p in self._parameters if p.is_categorical]
        if isinstance(combination, dict):
            unknown = sorted(set(combination) - {p.name for p in categorical})
            if unknown:
                raise ValueError(f"{unknown} are not categorical parameters of the set.")
            wanted = [(p, combination[p.name]) for p in categorical if p.name in combination]
        else:
            combination = tuple(combination)
            if len(combination) != len(categorical):
                raise ValueError(
                    f"A combination needs {len(categorical)} labels, one for each of "
                    f"{[p.name for p in categorical]} (got {len(combination)})."
                )
            wanted = list(zip(categorical, combination))

        array, single = self._as_values(values)
        mask = np.ones(array.shape[0], dtype=bool)
        for p, label in wanted:
            mask &= p._category_indices(array[:, self._index[p.name]]) == p.to_index(label)
        return bool(mask[0]) if single else mask

    # ------------------------------------------------------------------
    # Value arrays
    # ------------------------------------------------------------------

    def _as_values(self, values):
        """
        Check and normalise a value array. Returns (2-D array, single point?).
        Numeric sets get float arrays; sets with categorical parameters get
        object arrays (never strings, which would turn numbers into text).
        """
        if isinstance(values, np.ndarray):
            array = values
            if self.is_numeric and array.dtype.kind not in "biuf":
                array = array.astype(float)
        else:
            array = np.asarray(values, dtype=float if self.is_numeric else object)
        if array.ndim not in (1, 2):
            raise ValueError(f"Values must be 1-D (one point) or 2-D (points x parameters); got {array.ndim}-D.")
        single = array.ndim == 1
        if single:
            array = array[np.newaxis, :]
        if array.shape[1] != len(self):
            raise ValueError(
                f"Values have {array.shape[1]} columns but the set has {len(self)} parameters {list(self.names)}."
            )
        return array, single

    def _column(self, array, j):
        """Column j, as floats for numeric parameters."""
        column = array[:, j]
        if not self._parameters[j].is_categorical and column.dtype.kind not in "biuf":
            column = column.astype(float)
        return column

    def _empty_values(self, n: int) -> np.ndarray:
        return np.empty((n, len(self)), dtype=float if self.is_numeric else object)

    def _overridden(self, uniform_override) -> set:
        """Names whose prior is overridden: True -> all, False/None -> none, else the given names."""
        if uniform_override is True:
            return set(self.names)
        if not uniform_override:
            return set()
        names = {uniform_override} if isinstance(uniform_override, str) else set(uniform_override)
        unknown = sorted(names - set(self.names))
        if unknown:
            raise KeyError(f"uniform_override names {unknown} are not in the set {list(self.names)}.")
        return names

    # ------------------------------------------------------------------
    # Group actions
    # ------------------------------------------------------------------

    def log_prior(self, values, uniform_override: Union[bool, str, Iterable[str]] = False):
        """
        Joint ln prior: the sum of each parameter's ln prior over its column
        (ln densities per unit of each parameter's own spacing for continuous
        and discrete parameters, ln probabilities for categorical ones; see
        Parameter.log_prior).

        Parameters
        ----------
        values : array-like, shape (n_points, n_parameters) or (n_parameters,)
        uniform_override : bool, str or iterable of str, optional
            True overrides every parameter's prior with one uniform in its own
            spacing (see Parameter.log_prior); a name or names override only
            those parameters. Default False.

        Returns
        -------
        numpy.ndarray of shape (n_points,), or a float for a single point.
        Points with any value outside its parameter's allowed values give -inf.
        """
        overridden = self._overridden(uniform_override)

        one_point = values.ndim == 1 if isinstance(values, np.ndarray) else np.ndim(values) == 1
        if one_point and len(values) == len(self):
            # Single point (e.g. one MCMC step): each Parameter's single-value
            # fast path, stopping at the first impossible value.
            total = 0.0
            for p, v in zip(self._parameters, values):
                total += p.log_prior(v if p.is_categorical else float(v), uniform_override=p.name in overridden)
                if total == -math.inf:
                    return -math.inf
            return total

        array, single = self._as_values(values)
        total = np.zeros(array.shape[0])
        for j, p in enumerate(self._parameters):
            total += p.log_prior(self._column(array, j), uniform_override=p.name in overridden)
        return float(total[0]) if single else total

    def contains(self, values):
        """
        True for each point whose every value is allowed by its parameter
        (within bounds, a discrete step, or a known label).

        Returns
        -------
        numpy.ndarray of bool, shape (n_points,), or a bool for a single point.
        """
        array, single = self._as_values(values)
        allowed = np.ones(array.shape[0], dtype=bool)
        for j, p in enumerate(self._parameters):
            allowed &= np.asarray(p.contains(self._column(array, j)), dtype=bool)
        return bool(allowed[0]) if single else allowed

    @property
    def feature_names(self) -> tuple:
        """
        Column names of encode(): a parameter's name for continuous and
        discrete parameters, and "name=label" for each category of a
        categorical one.
        """
        names = []
        for p in self._parameters:
            if p.is_categorical:
                names.extend(f"{p.name}={label}" for label in p.categories)
            else:
                names.append(p.name)
        return tuple(names)

    @property
    def num_features(self) -> int:
        """Number of columns encode() produces."""
        return sum(p.num_values if p.is_categorical else 1 for p in self._parameters)

    def encode(self, values) -> np.ndarray:
        """
        Numeric feature matrix for a network that takes every parameter as
        input, including categorical ones.

        Continuous and discrete columns are mapped to the unit range with
        to_unit (keeping log spacing and the real spacing of discrete steps);
        each categorical column becomes one one-hot column per category. Use
        feature_names for the column names.

        Parameters
        ----------
        values : array-like, shape (n_points, n_parameters) or (n_parameters,)

        Returns
        -------
        float numpy.ndarray of shape (n_points, num_features), or
        (num_features,) for a single point.

        Raises
        ------
        ValueError
            For unknown categorical labels.
        """
        array, single = self._as_values(values)
        blocks = []
        for j, p in enumerate(self._parameters):
            column = self._column(array, j)
            if p.is_categorical:
                blocks.append(p.one_hot(column))
            else:
                blocks.append(np.asarray(p.to_unit(column), dtype=float)[:, np.newaxis])
        encoded = np.hstack(blocks) if blocks else np.empty((array.shape[0], 0))
        return encoded[0] if single else encoded

    def snap(self, values):
        """
        Move every value to its parameter's nearest allowed value (clip
        continuous values to the bounds, snap discrete values to the nearest
        step). Categorical labels have no nearest label, so an unknown label
        raises ValueError.

        Returns
        -------
        numpy.ndarray of the same shape as values.
        """
        array, single = self._as_values(values)
        out = self._empty_values(array.shape[0])
        for j, p in enumerate(self._parameters):
            column = self._column(array, j)
            if p.is_categorical:
                known = np.asarray(p.contains(column))
                if not known.all():
                    raise ValueError(
                        f"Parameter '{p.name}': unknown labels {sorted(set(column[~known].tolist()), key=str)}; "
                        f"expected one of {list(p.categories)}."
                    )
                out[:, j] = column
            else:
                out[:, j] = p.snap(column)
        return out[0] if single else out

    def to_unit(self, values) -> np.ndarray:
        """
        Each value mapped to [0, 1] by its parameter (see Parameter.to_unit).

        Returns
        -------
        float numpy.ndarray of the same shape as values.
        """
        array, single = self._as_values(values)
        out = np.empty(array.shape, dtype=float)
        for j, p in enumerate(self._parameters):
            out[:, j] = p.to_unit(self._column(array, j))
        return out[0] if single else out

    def from_unit(self, unit) -> np.ndarray:
        """
        Unit-box coordinates mapped back to parameter values, column by column
        (see Parameter.from_unit). The inverse of to_unit.

        Parameters
        ----------
        unit : array-like of floats in [0, 1], shape (n_points, n_parameters) or (n_parameters,)

        Returns
        -------
        numpy.ndarray: float for numeric sets, object (with labels) otherwise.
        """
        unit = np.asarray(unit, dtype=float)
        single = unit.ndim == 1
        if single:
            unit = unit[np.newaxis, :]
        if unit.ndim != 2 or unit.shape[1] != len(self):
            raise ValueError(f"Unit coordinates must have {len(self)} columns for {list(self.names)}.")
        out = self._empty_values(unit.shape[0])
        for j, p in enumerate(self._parameters):
            out[:, j] = p.from_unit(unit[:, j])
        return out[0] if single else out

    def bounds(self) -> np.ndarray:
        """
        (n_parameters, 2) array of [lower, upper] per parameter, for
        optimisers such as scipy.optimize. Infinite bounds stay infinite.

        Raises
        ------
        TypeError
            If the set has categorical parameters (they have no bounds); use
            ``ps.numeric().bounds()``.
        """
        if not self.is_numeric:
            raise TypeError(
                f"Categorical parameters {list(self.categorical().names)} have no bounds; "
                "use ps.numeric().bounds()."
            )
        return np.array([[p.lower, p.upper] for p in self._parameters], dtype=float)

    def center(self) -> np.ndarray:
        """
        A representative central point, e.g. to start an MCMC chain.

        Each parameter's value at the middle of its unit range: the midpoint
        of the bounds (geometric midpoint for log-spaced parameters), the
        middle step, or the middle category. For a continuous parameter with
        an infinite bound, the finite bound is used, or 0 if both are
        infinite.

        Returns
        -------
        1-D numpy.ndarray of length n_parameters.
        """
        out = self._empty_values(1)[0]
        for j, p in enumerate(self._parameters):
            if p.is_continuous and not (math.isfinite(p.lower) and math.isfinite(p.upper)):
                out[j] = p.lower if math.isfinite(p.lower) else (p.upper if math.isfinite(p.upper) else 0.0)
            else:
                out[j] = p.from_unit(0.5)
        return out

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample_unit(self, n: int, method: str = "random", rng=None, **options) -> np.ndarray:
        """
        Draw n points in the unit box [0, 1]^n_parameters.

        Parameters
        ----------
        n : int
            Number of points.
        method : {"random", "lhs", "sobol", "halton"}, optional
            "random": independent uniform draws. "lhs": Latin hypercube.
            "sobol" / "halton": scrambled low-discrepancy sequences (Sobol
            balances best when n is a power of 2). Default "random".
        rng : None, int or numpy.random.Generator, optional
            Seed or generator, for reproducible samples.
        **options
            Passed to the scipy.stats.qmc engine, e.g. ``optimization="random-cd"``
            for "lhs", or ``scramble=False``.

        Returns
        -------
        float numpy.ndarray of shape (n, n_parameters).
        """
        if method not in _SAMPLING_METHODS:
            raise ValueError(f"Unknown sampling method '{method}'; choose from {_SAMPLING_METHODS}.")
        if int(n) != n or n < 1:
            raise ValueError(f"n must be a positive integer (got {n}).")
        n = int(n)
        generator = np.random.default_rng(rng)
        if method == "random":
            if options:
                raise TypeError(f"'random' sampling takes no options (got {sorted(options)}).")
            return generator.random((n, len(self)))

        from scipy.stats import qmc  # only needed for these methods

        engine_class = {"lhs": qmc.LatinHypercube, "sobol": qmc.Sobol, "halton": qmc.Halton}[method]
        try:
            engine = engine_class(d=len(self), rng=generator, **options)
        except TypeError as error:
            if "rng" not in str(error):
                raise
            engine = engine_class(d=len(self), seed=generator, **options)  # scipy < 1.15
        return engine.random(n)

    def sample(self, n: int, method: str = "random", rng=None, **options) -> np.ndarray:
        """
        Draw n points and map them to parameter values (see sample_unit for
        the arguments).

        Discrete and categorical parameters receive their values with equal
        frequency, continuous ones are spread according to their spacing
        (uniform in log space when log_space=True). Priors are not used for
        sampling; weight or filter the points with log_prior if needed.

        Returns
        -------
        numpy.ndarray of shape (n, n_parameters): float for numeric sets,
        object (with labels) otherwise.
        """
        return self.from_unit(self.sample_unit(n, method=method, rng=rng, **options))

    def grid(self, steps: Union[int, dict] = 10, max_points: int = 1_000_000) -> np.ndarray:
        """
        Every combination of each parameter's grid values (a full factorial
        grid).

        Parameters
        ----------
        steps : int or dict, optional
            Number of grid points for each continuous parameter, or a
            {name: steps} dict giving it per continuous parameter. Discrete
            and categorical parameters always use all their values. Default 10.
        max_points : int, optional
            Raise ValueError rather than build a grid with more points than
            this. Default 1,000,000.

        Returns
        -------
        numpy.ndarray of shape (n_points, n_parameters), the first parameter
        varying slowest.
        """
        if isinstance(steps, dict):
            continuous = {p.name for p in self._parameters if p.is_continuous}
            missing = sorted(continuous - set(steps))
            extra = sorted(set(steps) - continuous)
            if missing or extra:
                raise ValueError(
                    f"steps dict must give every continuous parameter (missing {missing}, "
                    f"not continuous or unknown {extra})."
                )
        axes = []
        for p in self._parameters:
            count = steps[p.name] if isinstance(steps, dict) and p.is_continuous else steps
            axes.append(list(p.generate_grid(count)))
        size = math.prod(len(axis) for axis in axes)
        if size > max_points:
            raise ValueError(f"The grid would have {size:,} points (max_points={max_points:,}).")
        out = self._empty_values(size)
        for i, point in enumerate(itertools.product(*axes)):
            out[i] = point
        return out

    # ------------------------------------------------------------------
    # Saving and loading
    # ------------------------------------------------------------------

    def _to_dict(self) -> dict:
        return {"format_version": FORMAT_VERSION, "parameters": [p._to_dict() for p in self._parameters]}

    @classmethod
    def _from_dict(cls, data: dict, strict: bool = True) -> "ParameterSet":
        version = data.get("format_version")
        if version != FORMAT_VERSION or "parameters" not in data:
            raise ValueError(
                f"Unsupported parameter-set format_version {version!r} (expected {FORMAT_VERSION})."
            )
        return cls(Parameter._from_dict(entry, strict=strict) for entry in data["parameters"])

    def save_parameter_set(self, path=None, name: Optional[str] = None) -> str:
        """
        Save the set as one JSON file.

        Parameters
        ----------
        path : str or path-like, optional
            File to write, or an existing directory (the file is then named
            ``<name>.param_set``). Default: the current directory.
        name : str, optional
            File name (without extension) when path is a directory or
            omitted. Default "parameter_set".

        Returns
        -------
        str
            Path of the written file.
        """
        filename = f"{name or 'parameter_set'}.param_set"
        target = filename if path is None else os.fspath(path)
        if os.path.isdir(target):
            target = os.path.join(target, filename)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self._to_dict(), f, indent=2)
        return target

    @classmethod
    def read_parameter_set(cls, path, strict: bool = True) -> "ParameterSet":
        """
        Load a set saved by save_parameter_set.

        Parameters
        ----------
        path : str or path-like
        strict : bool, optional
            Passed to Parameter loading: if True (default), a prior that
            cannot be restored raises ValueError; if False, it warns and uses
            the default prior.

        Raises
        ------
        ValueError
            If the file is not a JSON parameter-set file.
        """
        path = os.fspath(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"'{path}' is not a JSON parameter-set file.") from error
        return cls._from_dict(data, strict=strict)

    @classmethod
    def from_parameter_files(cls, paths: Sequence, strict: bool = True) -> "ParameterSet":
        """A set built from individual .param files, in the order given."""
        return cls(Parameter.read_parameter(p, strict=strict) for p in paths)
