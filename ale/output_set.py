#!/usr/bin/env python3
"""
OutputSet: an ordered, immutable group of Outputs.

The continuous outputs are the regression targets, and at most one
categorical output is the class target. Group actions work on 2-D arrays of
shape (n_points, n_regression_outputs) in ``regression_names`` order, with a
list of OutputScaling (one per regression output) in the same order.
"""

from __future__ import annotations

import json
import os
from typing import Iterable, Optional

import numpy as np

from .output import Output

FORMAT_VERSION = 1


class OutputSet:
    """
    An ordered, immutable group of Outputs: continuous regression targets and
    at most one categorical class target.

    Group actions take 2-D arrays of shape (n_points, n_regression_outputs)
    with columns in ``regression_names`` order (a 1-D array is one point),
    and lists of OutputScaling in the same order.
    """

    __slots__ = ("_outputs", "_index")

    def __init__(self, outputs: Iterable[Output] = ()):
        outputs = tuple(outputs)
        for o in outputs:
            if not isinstance(o, Output):
                raise TypeError(f"OutputSet holds Output objects (got {type(o).__name__}).")
        names = [o.name for o in outputs]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"Output names must be unique; duplicated: {duplicates}.")
        categorical = [o.name for o in outputs if o.is_categorical]
        if len(categorical) > 1:
            raise ValueError(f"An OutputSet can have at most one categorical (class) output; got {categorical}.")
        object.__setattr__(self, "_outputs", outputs)
        object.__setattr__(self, "_index", {name: i for i, name in enumerate(names)})

    def __setattr__(self, name, value):
        raise AttributeError("OutputSet cannot be changed; use with_output, without or subset.")

    def __delattr__(self, name):
        raise AttributeError("OutputSet cannot be changed; use with_output, without or subset.")

    def __reduce__(self):
        return (OutputSet, (self._outputs,))

    # ------------------------------------------------------------------
    # Collection behaviour
    # ------------------------------------------------------------------

    @property
    def outputs(self) -> tuple:
        return self._outputs

    @property
    def names(self) -> tuple:
        return tuple(self._index)

    @property
    def regression_outputs(self) -> tuple:
        """The continuous outputs, in order."""
        return tuple(o for o in self._outputs if o.is_continuous)

    @property
    def regression_names(self) -> tuple:
        """Column order of the group actions."""
        return tuple(o.name for o in self.regression_outputs)

    @property
    def class_output(self) -> Optional[Output]:
        """The categorical class target, or None."""
        for o in self._outputs:
            if o.is_categorical:
                return o
        return None

    def __len__(self):
        return len(self._outputs)

    def __iter__(self):
        return iter(self._outputs)

    def __contains__(self, item):
        if isinstance(item, Output):
            return item.name in self._index and self[item.name] == item
        return item in self._index

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                return self._outputs[self._index[key]]
            except KeyError:
                raise KeyError(f"No output named '{key}'; outputs are {list(self.names)}.") from None
        if isinstance(key, slice):
            return OutputSet(self._outputs[key])
        if isinstance(key, (int, np.integer)):
            return self._outputs[key]
        raise TypeError(f"Index an OutputSet with a name, an integer or a slice (got {type(key).__name__}).")

    def __eq__(self, other):
        if not isinstance(other, OutputSet):
            return NotImplemented
        return self._outputs == other._outputs

    def __hash__(self):
        return hash(self._outputs)

    def __repr__(self):
        return f"OutputSet({list(self._outputs)!r})"

    def __str__(self):
        return "\n".join(str(o) for o in self._outputs)

    def with_output(self, output: Output, replace: bool = False) -> "OutputSet":
        """A new set with output added at the end, or replacing one of the same name if replace=True."""
        if output.name in self._index:
            if not replace:
                raise ValueError(f"An output named '{output.name}' is already in the set; pass replace=True.")
            items = list(self._outputs)
            items[self._index[output.name]] = output
            return OutputSet(items)
        return OutputSet(self._outputs + (output,))

    def without(self, *names: str) -> "OutputSet":
        missing = [n for n in names if n not in self._index]
        if missing:
            raise KeyError(f"No outputs named {missing}; outputs are {list(self.names)}.")
        return OutputSet(o for o in self._outputs if o.name not in names)

    def subset(self, names: Iterable[str]) -> "OutputSet":
        return OutputSet(self[n] for n in names)

    # ------------------------------------------------------------------
    # Group actions on regression outputs
    # ------------------------------------------------------------------

    def _as_values(self, values):
        array = np.asarray(values, dtype=float)
        single = array.ndim == 1
        if single:
            array = array[np.newaxis, :]
        n = len(self.regression_outputs)
        if array.ndim != 2 or array.shape[1] != n:
            raise ValueError(f"Values must have {n} columns for {list(self.regression_names)}.")
        return array, single

    def _check_scalings(self, scalings):
        scalings = list(scalings)
        if len(scalings) != len(self.regression_outputs):
            raise ValueError(f"Need one OutputScaling per regression output ({len(self.regression_outputs)}).")
        return scalings

    def fit_scaling(self, values) -> list:
        """Fit each regression output's scaling to its column; returns a list in column order."""
        array, _ = self._as_values(values)
        return [o.fit_scaling(array[:, j]) for j, o in enumerate(self.regression_outputs)]

    def _apply(self, method, values, scalings):
        array, single = self._as_values(values)
        scalings = self._check_scalings(scalings)
        out = np.empty_like(array)
        for j, (o, s) in enumerate(zip(self.regression_outputs, scalings)):
            out[:, j] = getattr(o, method)(array[:, j], s)
        return out[0] if single else out

    def normalize(self, values, scalings) -> np.ndarray:
        """Physical values to normalised model units, column by column."""
        return self._apply("normalize", values, scalings)

    def denormalize(self, values, scalings) -> np.ndarray:
        """Normalised model units back to physical values, column by column."""
        return self._apply("denormalize", values, scalings)

    def denormalize_std(self, values, scalings) -> np.ndarray:
        """Normalised stds to the transformed space (physical units, or dex for log outputs)."""
        return self._apply("denormalize_std", values, scalings)

    def within_limits(self, values) -> np.ndarray:
        """True for each point whose every regression output is within its physical limits."""
        array, single = self._as_values(values)
        ok = np.ones(array.shape[0], dtype=bool)
        for j, o in enumerate(self.regression_outputs):
            ok &= np.asarray(o.within_limits(array[:, j]), dtype=bool)
        return bool(ok[0]) if single else ok

    # ------------------------------------------------------------------
    # Saving and loading
    # ------------------------------------------------------------------

    def _to_dict(self) -> dict:
        return {"format_version": FORMAT_VERSION, "outputs": [o._to_dict() for o in self._outputs]}

    @classmethod
    def _from_dict(cls, data: dict) -> "OutputSet":
        version = data.get("format_version")
        if version != FORMAT_VERSION or "outputs" not in data:
            raise ValueError(f"Unsupported output-set format_version {version!r} (expected {FORMAT_VERSION}).")
        return cls(Output._from_dict(entry) for entry in data["outputs"])

    def save_output_set(self, path=None, name: Optional[str] = None) -> str:
        """
        Save as JSON to ``path`` (a file, or an existing directory where the
        file is named ``<name>.output_set``; default "output_set" in the
        current directory). Returns the path written.
        """
        filename = f"{name or 'output_set'}.output_set"
        target = filename if path is None else os.fspath(path)
        if os.path.isdir(target):
            target = os.path.join(target, filename)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self._to_dict(), f, indent=2)
        return target

    @classmethod
    def read_output_set(cls, path) -> "OutputSet":
        """Load a set saved by save_output_set."""
        path = os.fspath(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"'{path}' is not a JSON output-set file.") from error
        return cls._from_dict(data)
