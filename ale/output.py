#!/usr/bin/env python3
"""
Output: one simulator quantity an emulator predicts (see output_set.py for
OutputSet, which groups them).

An Output is a fixed definition of one simulator output:

* continuous: a quantity the regressors predict, e.g. a magnitude, colour,
  luminosity or radius. ``log_space=True`` models log10(value), for
  quantities that span several decades (inputs must then be positive).
  ``scaling`` says how the (possibly logged) values are normalised before
  training: "standard" (subtract the mean, divide by the standard deviation;
  the default), "minmax" (map the training range to [0, 1]) or "none".
  Optional physical limits (``lower``/``upper``) let predictions outside them
  be flagged.
* categorical: the class target a classifier predicts, e.g. a validity flag
  or an evolutionary region. ``categories`` lists the labels. Which classes
  get their own regressors is decided by the training data (every class
  whose rows have output values and enough runs), and which classes an
  analysis accepts is decided by the analysis, not here.

The statistics used for normalising (offset and scale) are fitted from data
and kept separately, in an OutputScaling, because each part of an emulator
(each combination and class) fits its own. Outputs themselves never change.

Normalised value:   z = (transform(y) - offset) / scale
                    transform(y) = log10(y) if log_space else y

Uncertainties: a standard deviation in normalised units converts exactly to
the transformed space (std * scale). For log-space outputs that is a std in
log10 units, which is asymmetric in physical units; convert samples with
denormalize instead.

"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field, fields
from typing import Optional

import numpy as np

from .parameter import Parameter

OUTPUT_KINDS = ("continuous", "categorical")
SCALINGS = ("standard", "minmax", "none")


# ======================================================================
# Fitted scaling
# ======================================================================

@dataclass(frozen=True)
class OutputScaling:
    """
    Normalisation fitted to one output's training data:
    z = (transform(y) - offset) / scale.

    Attributes
    ----------
    offset, scale : float
        Fitted from the transformed values (mean and std for "standard",
        minimum and range for "minmax", 0 and 1 for "none").
    method : str
        The scaling method it was fitted with.
    n : int
        Number of values it was fitted on.
    """

    offset: float
    scale: float
    method: str
    n: int

    def to_dict(self) -> dict:
        return {"offset": self.offset, "scale": self.scale, "method": self.method, "n": self.n}

    @classmethod
    def from_dict(cls, data: dict) -> "OutputScaling":
        return cls(float(data["offset"]), float(data["scale"]), str(data["method"]), int(data["n"]))


# ======================================================================
# Output
# ======================================================================

@dataclass(eq=False, frozen=True)
class Output:
    """
    One simulator output.

    Parameters
    ----------
    name : str
        Column name in the training data.
    kind : {"continuous", "categorical"}, optional
        Inferred as "categorical" when categories are given, else
        "continuous".
    log_space : bool, optional
        Continuous only: model log10(value). Values must be positive.
    scaling : {"standard", "minmax", "none"}, optional
        Continuous only: how transformed values are normalised. Default
        "standard".
    lower, upper : float or None, optional
        Continuous only: physical limits, in physical units, used to flag
        predictions outside them. None means no limit on that side.
    categories : sequence or None
        Categorical only: the class labels (all str, all bool or all
        numbers), in order.
    """

    name: str
    kind: Optional[str] = None
    log_space: bool = False
    scaling: str = "standard"
    lower: Optional[float] = None
    upper: Optional[float] = None
    categories: Optional[tuple] = None

    _labels: Optional[Parameter] = field(default=None, init=False, repr=False, compare=False)

    def _set(self, **values):
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __post_init__(self):
        label = f"Output '{self.name}'"
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"An Output needs a name (got {self.name!r}).")

        kind = self.kind
        if kind is None:
            kind = "categorical" if self.categories is not None else "continuous"
        if not isinstance(kind, str) or kind.strip().lower() not in OUTPUT_KINDS:
            raise ValueError(f"{label}: kind must be one of {OUTPUT_KINDS} (got {self.kind!r}).")
        self._set(kind=kind.strip().lower())

        if self.kind == "continuous":
            self._validate_continuous(label)
        else:
            self._validate_categorical(label)

    def _validate_continuous(self, label):
        if self.categories is not None:
            raise ValueError(f"{label}: categories are for categorical outputs.")
        if not isinstance(self.scaling, str) or self.scaling.strip().lower() not in SCALINGS:
            raise ValueError(f"{label}: scaling must be one of {SCALINGS} (got {self.scaling!r}).")
        self._set(scaling=self.scaling.strip().lower())
        lower = None if self.lower is None else float(self.lower)
        upper = None if self.upper is None else float(self.upper)
        if (lower is not None and math.isnan(lower)) or (upper is not None and math.isnan(upper)):
            raise ValueError(f"{label}: limits cannot be NaN.")
        if lower is not None and upper is not None and not lower < upper:
            raise ValueError(f"{label}: lower limit ({lower}) must be below the upper limit ({upper}).")
        if self.log_space and lower is not None and lower < 0:
            raise ValueError(f"{label}: a log-space output cannot have a negative lower limit (got {lower}).")
        self._set(lower=lower, upper=upper)

    def _validate_categorical(self, label):
        if self.log_space:
            raise ValueError(f"{label}: log_space does not apply to categorical outputs.")
        if self.lower is not None or self.upper is not None:
            raise ValueError(f"{label}: limits do not apply to categorical outputs.")
        if self.categories is None:
            raise ValueError(f"{label}: a categorical output needs categories.")
        labels = Parameter(self.name, categories=self.categories)  # checks and normalises the labels
        self._set(scaling="none", categories=labels.categories, _labels=labels)

    # ------------------------------------------------------------------
    # Kind helpers
    # ------------------------------------------------------------------

    @property
    def is_continuous(self) -> bool:
        return self.kind == "continuous"

    @property
    def is_categorical(self) -> bool:
        return self.kind == "categorical"

    def _require(self, kind, purpose):
        if self.kind != kind:
            raise TypeError(f"Output '{self.name}': {purpose} is only for {kind} outputs.")

    # ------------------------------------------------------------------
    # Continuous: transform, scaling, limits
    # ------------------------------------------------------------------

    def transform(self, y) -> np.ndarray:
        """
        Physical values to the transformed space the scaling works in:
        log10(y) if log_space, else y unchanged.

        Raises
        ------
        ValueError
            For non-positive values of a log-space output.
        """
        self._require("continuous", "transform")
        y = np.asarray(y, dtype=float)
        if not self.log_space:
            return y
        with np.errstate(invalid="ignore"):
            bad = y <= 0
        if np.any(bad):
            raise ValueError(
                f"Output '{self.name}' is log-space, but {int(np.sum(bad))} value(s) are zero or negative."
            )
        return np.log10(y)

    def inverse_transform(self, t) -> np.ndarray:
        """Transformed values back to physical units (10**t if log_space)."""
        self._require("continuous", "inverse_transform")
        t = np.asarray(t, dtype=float)
        return 10.0 ** t if self.log_space else t

    def fit_scaling(self, y) -> OutputScaling:
        """
        Fit the normalisation to physical values y (NaNs are ignored).

        Raises
        ------
        ValueError
            If there are no finite values, or log-space values are not positive.
        """
        self._require("continuous", "fit_scaling")
        y = np.asarray(y, dtype=float).ravel()
        y = y[~np.isnan(y)]
        if y.size == 0 or not np.all(np.isfinite(y)):
            raise ValueError(f"Output '{self.name}': fit_scaling needs at least one value, all finite.")
        t = self.transform(y)
        if self.scaling == "standard":
            offset, scale = float(t.mean()), float(t.std())
        elif self.scaling == "minmax":
            offset, scale = float(t.min()), float(t.max() - t.min())
        else:
            offset, scale = 0.0, 1.0
        if not scale > 0:
            warnings.warn(
                f"Output '{self.name}' is constant in the data it was fitted on; using scale 1.", UserWarning
            )
            scale = 1.0
        return OutputScaling(offset, scale, self.scaling, int(y.size))

    def normalize(self, y, scaling: OutputScaling) -> np.ndarray:
        """Physical values to normalised model units."""
        return (self.transform(y) - scaling.offset) / scaling.scale

    def denormalize(self, z, scaling: OutputScaling) -> np.ndarray:
        """Normalised model units (predictions or samples) back to physical values."""
        self._require("continuous", "denormalize")
        return self.inverse_transform(np.asarray(z, dtype=float) * scaling.scale + scaling.offset)

    def denormalize_std(self, std_z, scaling: OutputScaling) -> np.ndarray:
        """
        A standard deviation in normalised units converted to the transformed
        space: physical units for linear outputs, log10 units ("dex") for
        log-space outputs. Exact, because the scaling is linear.
        """
        self._require("continuous", "denormalize_std")
        return np.asarray(std_z, dtype=float) * scaling.scale

    def within_limits(self, y) -> np.ndarray:
        """True where physical values lie within the limits (NaN never does)."""
        self._require("continuous", "within_limits")
        y = np.asarray(y, dtype=float)
        lower = -np.inf if self.lower is None else self.lower
        upper = np.inf if self.upper is None else self.upper
        with np.errstate(invalid="ignore"):
            result = (y >= lower) & (y <= upper)
        return bool(result) if result.ndim == 0 else result

    # ------------------------------------------------------------------
    # Categorical: labels
    # ------------------------------------------------------------------

    @property
    def num_classes(self) -> int:
        self._require("categorical", "num_classes")
        return len(self.categories)

    def to_index(self, labels):
        """Class labels to their positions in categories (unknown labels raise ValueError)."""
        self._require("categorical", "to_index")
        return self._labels.to_index(labels)

    def from_index(self, index):
        """Positions in categories back to class labels."""
        self._require("categorical", "from_index")
        return self._labels.from_index(index)

    def one_hot(self, labels) -> np.ndarray:
        """One-hot encoding of class labels, shape labels.shape + (num_classes,)."""
        self._require("categorical", "one_hot")
        return self._labels.one_hot(labels)

    def contains(self, labels):
        """True where a label is one of the categories."""
        self._require("categorical", "contains")
        return self._labels.contains(labels)

    # ------------------------------------------------------------------
    # Equality, display, serialisation
    # ------------------------------------------------------------------

    def __eq__(self, other):
        if not isinstance(other, Output):
            return NotImplemented
        return all(getattr(self, f.name) == getattr(other, f.name) for f in fields(self) if f.compare)

    def __hash__(self):
        return hash((self.name, self.kind, self.log_space, self.scaling, self.lower, self.upper,
                     self.categories))

    def __reduce__(self):
        return (Output, tuple(getattr(self, f.name) for f in fields(self) if f.init))

    def __str__(self):
        if self.is_categorical:
            return f"Output {self.name}: categorical, classes {list(self.categories)}"
        limits = "" if self.lower is None and self.upper is None else f", limits [{self.lower}, {self.upper}]"
        return f"Output {self.name}: continuous, {'log10 ' if self.log_space else ''}{self.scaling} scaling{limits}"

    def _to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "log_space": self.log_space,
            "scaling": self.scaling,
            "lower": self.lower,
            "upper": self.upper,
            "categories": None if self.categories is None else list(self.categories),
        }

    @classmethod
    def _from_dict(cls, data: dict) -> "Output":
        data = dict(data)
        if data.get("kind") == "categorical":
            data.pop("scaling", None)  # fixed to "none" for categorical outputs
        known = {f.name for f in fields(cls) if f.init}
        unknown = sorted(set(data) - known)
        if unknown:
            warnings.warn(f"Ignoring unknown keys in output data: {unknown}", UserWarning)
        return cls(**{k: v for k, v in data.items() if k in known})
