#!/usr/bin/env python3
"""
ParameterMap: converts values from the parameter space a sampler explores
(the source ParameterSet, where the priors live) into the parameter space the
simulator and the networks take as inputs (the target ParameterSet).

Each target parameter is either

* passed through: a source parameter with the same name is copied across, or
* derived: computed by a function of source columns.

A derived function names the source columns it needs by its argument names.
An argument with a default value is a fixed constant unless the source set has
a parameter of that name:

    def helium(Y_p, Z, dYdZ=1.5):
        return Y_p + dYdZ * Z

    sampled = ParameterSet([mass, Z, age, Y_p])
    inputs = ParameterSet([mass, Z, age, Y])
    to_inputs = ParameterMap(sampled, inputs, derived={"Y": helium})

    to_inputs.map(values)        # source-column values -> target-column values
    to_inputs.valid(values)      # True where every target value is allowed
    to_inputs.log_prior(values)  # source priors, -inf where the target is not valid

Functions receive one NumPy array per argument (one entry per point) and must
return an array of the same length, so write them with NumPy operations. To be
saved and loaded, they must be module-level functions in an importable module.

Values follow the ParameterSet conventions: 2-D arrays of shape
(n_points, n_parameters) in the set's column order, or a 1-D array for a
single point; float arrays for numeric sets, object arrays with labels when a
set has categorical parameters.

A ParameterMap cannot be changed once created.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import warnings
from typing import Callable, Dict, Optional, Union, Iterable

import numpy as np

from .parameter_set import ParameterSet

FORMAT_VERSION = 1


def _function_inputs(name: str, func: Callable, source: ParameterSet) -> tuple:
    """
    The source columns a derived function takes, from its argument names.
    Arguments named after source parameters are passed those columns;
    arguments with defaults that are not source parameters keep their
    defaults; anything else is an error.
    """
    if not callable(func):
        raise TypeError(f"The function for derived parameter '{name}' is not callable.")
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        raise TypeError(
            f"The function for derived parameter '{name}' has no inspectable signature; "
            "use a Python function whose argument names are source parameter names."
        ) from None

    inputs = []
    for arg in signature.parameters.values():
        if arg.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(
                f"The function for derived parameter '{name}' takes *args or **kwargs; "
                "name each source parameter it needs as an argument."
            )
        if arg.kind is inspect.Parameter.POSITIONAL_ONLY:
            raise TypeError(
                f"The function for derived parameter '{name}' has positional-only argument '{arg.name}'; "
                "arguments are passed by name."
            )
        if arg.name in source:
            inputs.append(arg.name)
        elif arg.default is inspect.Parameter.empty:
            raise ValueError(
                f"Derived parameter '{name}': argument '{arg.name}' is not a source parameter "
                f"({list(source.names)}) and has no default value."
            )
    if not inputs:
        raise ValueError(f"Derived parameter '{name}': its function uses no source parameters.")
    return tuple(inputs)


class ParameterMap:
    """
    Converts source-set values (what a sampler explores) into target-set values
    (what the simulator and networks take).

    Parameters
    ----------
    source : ParameterSet
        The parameters a sampler walks through; their priors define the prior.
    target : ParameterSet
        The model inputs.
    derived : dict, optional
        {target name: function} for target parameters computed from source
        columns. Every other target parameter must be a source parameter of
        the same name and kind, and is copied across.

    Raises
    ------
    ValueError, TypeError
        If a target parameter is neither passed through nor derived, a derived
        name is not in the target or also exists in the source, a passed-through
        parameter changes kind, or a function's arguments do not match the
        source.
    """

    __slots__ = ("_source", "_target", "_derived", "_inputs", "_plan", "_checked")

    def __init__(self, source: ParameterSet, target: ParameterSet, derived: Optional[Dict[str, Callable]] = None):
        if not isinstance(source, ParameterSet) or not isinstance(target, ParameterSet):
            raise TypeError("source and target must be ParameterSets.")
        derived = dict(derived or {})

        not_in_target = sorted(set(derived) - set(target.names))
        if not_in_target:
            raise ValueError(f"Derived parameters {not_in_target} are not in the target set {list(target.names)}.")
        clash = sorted(set(derived) & set(source.names))
        if clash:
            raise ValueError(
                f"{clash} are both source parameters and derived; a target parameter is either passed "
                "through from the source or derived, not both."
            )

        plan = []
        missing = []
        for p in target:
            if p.name in derived:
                plan.append(("derived", p.name))
            elif p.name in source:
                if source[p.name].kind != p.kind:
                    raise ValueError(
                        f"Parameter '{p.name}' is {source[p.name].kind} in the source but {p.kind} in the target."
                    )
                plan.append(("copy", source.index(p.name)))
            else:
                missing.append(p.name)
        if missing:
            raise ValueError(
                f"Target parameters {missing} are neither source parameters nor derived; "
                "give a function for each in derived=."
            )

        inputs = {name: _function_inputs(name, func, source) for name, func in derived.items()}

        # Target columns log_prior must check. A passed-through column whose
        # target Parameter equals the source one is already guaranteed allowed
        # wherever the source prior is finite.
        checked = tuple(
            j for j, (kind, item) in enumerate(plan)
            if kind == "derived" or target[j] != source[item]
        )

        object.__setattr__(self, "_source", source)
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_derived", derived)
        object.__setattr__(self, "_inputs", inputs)
        object.__setattr__(self, "_plan", tuple(plan))
        object.__setattr__(self, "_checked", checked)

    def __setattr__(self, name, value):
        raise AttributeError("ParameterMap cannot be changed; create a new one.")

    def __delattr__(self, name):
        raise AttributeError("ParameterMap cannot be changed; create a new one.")

    def __reduce__(self):
        return (ParameterMap, (self._source, self._target, dict(self._derived)))

    # ------------------------------------------------------------------
    # Description
    # ------------------------------------------------------------------

    @property
    def source(self) -> ParameterSet:
        """The parameters a sampler explores."""
        return self._source

    @property
    def target(self) -> ParameterSet:
        """The model inputs."""
        return self._target

    @property
    def derived(self) -> dict:
        """{target name: function} for the derived parameters (a copy)."""
        return dict(self._derived)

    @property
    def derived_names(self) -> tuple:
        """Target parameters computed by functions, in target order."""
        return tuple(name for kind, name in self._plan if kind == "derived")

    @property
    def passthrough_names(self) -> tuple:
        """Target parameters copied from the source, in target order."""
        return tuple(p.name for p, (kind, _) in zip(self._target, self._plan) if kind == "copy")

    def inputs_of(self, name: str) -> tuple:
        """The source parameters a derived parameter's function uses."""
        try:
            return self._inputs[name]
        except KeyError:
            raise KeyError(f"'{name}' is not a derived parameter; derived are {list(self._inputs)}.") from None

    def __eq__(self, other):
        if not isinstance(other, ParameterMap):
            return NotImplemented
        return (self._source == other._source and self._target == other._target
                and self._derived.keys() == other._derived.keys()
                and all(self._derived[k] is other._derived[k] for k in self._derived))

    def __hash__(self):
        return hash((self._source, self._target, tuple(sorted(self._derived))))

    def __repr__(self):
        return (f"ParameterMap(source={list(self._source.names)}, target={list(self._target.names)}, "
                f"derived={list(self._derived)})")

    # ------------------------------------------------------------------
    # Mapping
    # ------------------------------------------------------------------

    def map(self, values) -> np.ndarray:
        """
        Convert source values to target values.

        Parameters
        ----------
        values : array-like, shape (n_points, len(source)) or (len(source),)

        Returns
        -------
        numpy.ndarray, shape (n_points, len(target)) or (len(target),):
        float for a numeric target, object (with labels) otherwise.

        Raises
        ------
        ValueError
            If a derived function returns the wrong number of values.
        """
        array, single = self._source._as_values(values)
        n = array.shape[0]
        out = self._target._empty_values(n)
        for j, (kind, item) in enumerate(self._plan):
            if kind == "copy":
                out[:, j] = self._source._column(array, item)
            else:
                out[:, j] = self._evaluate(item, array, n)
        return out[0] if single else out

    __call__ = map

    def _evaluate(self, name, array, n):
        arguments = {arg: self._source._column(array, self._source.index(arg)) for arg in self._inputs[name]}
        result = np.asarray(self._derived[name](**arguments))
        if result.ndim == 0:
            result = np.full(n, result[()])
        if result.shape != (n,):
            raise ValueError(
                f"The function for derived parameter '{name}' returned shape {result.shape} for {n} points; "
                f"it should return one value per point, shape ({n},)."
            )
        return result

    def valid(self, values):
        """
        True for each point whose target values are all allowed by the target
        parameters (within bounds, a discrete step, a known label). Use it to
        reject points whose derived values fall outside the range the
        simulator or networks accept. The source priors are not consulted;
        log_prior combines both.

        Returns
        -------
        numpy.ndarray of bool, shape (n_points,), or a bool for a single point.
        """
        return self._target.contains(self.map(values))

    def log_prior(self, values, uniform_override: Union[bool, str, Iterable[str]] = False):
        """
        The prior a sampler in the source space should use: the source set's
        joint ln prior, with -inf wherever the mapped target values are not
        allowed.

        Parameters
        ----------
        values : array-like, shape (n_points, len(source)) or (len(source),)
        uniform_override : bool, str or iterable of str, optional
            Passed to the source set's log_prior (names are source names).

        Returns
        -------
        numpy.ndarray of shape (n_points,), or a float for a single point.
        """
        array, single = self._source._as_values(values)
        prior = np.atleast_1d(self._source.log_prior(array, uniform_override=uniform_override))
        finite = np.isfinite(prior)
        if finite.any() and self._checked:
            rows = array[finite]
            allowed = np.ones(rows.shape[0], dtype=bool)
            for j in self._checked:
                kind, item = self._plan[j]
                column = (self._source._column(rows, item) if kind == "copy"
                          else self._evaluate(item, rows, rows.shape[0]))
                allowed &= np.asarray(self._target[j].contains(column), dtype=bool)
            prior[np.flatnonzero(finite)[~allowed]] = -np.inf
        return float(prior[0]) if single else prior

    # ------------------------------------------------------------------
    # Saving and loading
    # ------------------------------------------------------------------

    def _to_dict(self) -> dict:
        functions = {}
        for name, func in self._derived.items():
            module = getattr(func, "__module__", None)
            qualname = getattr(func, "__qualname__", None)
            if module is None or qualname is None or "<" in qualname:
                warnings.warn(
                    f"The function for derived parameter '{name}' ({func!r}) is a lambda, nested function or "
                    "callable object and cannot be restored when loading; define it as a module-level function.",
                    UserWarning,
                )
            elif module == "__main__":
                warnings.warn(
                    f"The function for derived parameter '{name}' is defined in __main__ and can only be "
                    "restored from that same script.",
                    UserWarning,
                )
            functions[name] = {"module": module, "qualname": qualname}
        return {
            "format_version": FORMAT_VERSION,
            "source": self._source._to_dict(),
            "target": self._target._to_dict(),
            "derived": functions,
        }

    @classmethod
    def _from_dict(cls, data: dict, strict: bool = True) -> "ParameterMap":
        version = data.get("format_version")
        if version != FORMAT_VERSION:
            raise ValueError(f"Unsupported parameter-map format_version {version!r} (expected {FORMAT_VERSION}).")
        source = ParameterSet._from_dict(data["source"], strict=strict)
        target = ParameterSet._from_dict(data["target"], strict=strict)
        derived = {}
        for name, info in data.get("derived", {}).items():
            try:
                obj = importlib.import_module(info["module"])
                for attr in info["qualname"].split("."):
                    obj = getattr(obj, attr)
            except Exception as error:
                raise ValueError(
                    f"Could not import the function for derived parameter '{name}' "
                    f"('{info.get('qualname')}' from '{info.get('module')}'): {error}."
                ) from None
            derived[name] = obj
        return cls(source, target, derived)

    def save_parameter_map(self, path=None, name: Optional[str] = None) -> str:
        """
        Save the map (both sets and the derived functions' locations) as JSON.

        Parameters
        ----------
        path : str or path-like, optional
            File to write, or an existing directory (the file is then named
            ``<name>.param_map``). Default: the current directory.
        name : str, optional
            File name (without extension) when path is a directory or
            omitted. Default "parameter_map".

        Returns
        -------
        str
            Path of the written file.
        """
        filename = f"{name or 'parameter_map'}.param_map"
        target = filename if path is None else os.fspath(path)
        if os.path.isdir(target):
            target = os.path.join(target, filename)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self._to_dict(), f, indent=2)
        return target

    @classmethod
    def read_parameter_map(cls, path, strict: bool = True) -> "ParameterMap":
        """
        Load a map saved by save_parameter_map. The derived functions are
        imported by module and name.

        Parameters
        ----------
        path : str or path-like
        strict : bool, optional
            Passed to Parameter loading for the priors.

        Raises
        ------
        ValueError
            If the file is not a JSON parameter-map file, or a function or
            prior cannot be restored.
        """
        path = os.fspath(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"'{path}' is not a JSON parameter-map file.") from error
        return cls._from_dict(data, strict=strict)
