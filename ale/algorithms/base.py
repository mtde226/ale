#!/usr/bin/env python3
"""
The interface every emulator algorithm implements, plus the pieces shared by
all of them: warnings, ensembles, uncertainty summaries, calibration and
saving.

Algorithms work entirely in model units. Inputs X are float arrays of shape
(n_points, n_inputs), normally unit-box coordinates from ParameterSet.to_unit
or ParameterSet.encode. Regression targets Y are float arrays of shape
(n_points, n_outputs) in normalised output units (OutputSet.normalize); NaN
marks a missing target, which is left out of that output's training. Class
targets are integer class indices 0 .. n_classes - 1.

Uncertainty is epistemic only: the training data are noise-free simulator
outputs. Regressors report it as a variance in normalised units
(predict_moments) and, where they can, as samples (predict_samples).
"""

from __future__ import annotations

import abc
import json
import math
import os
import warnings
from statistics import NormalDist
from typing import Callable, Optional

import numpy as np


class EmulatorWarning(UserWarning):
    """Warnings about algorithm choices and data sizes (filterable as a group)."""


def _as_2d(array, name: str) -> np.ndarray:
    array = np.asarray(array, dtype=float)
    if array.ndim == 1:
        array = array[:, np.newaxis]
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array (n_points, n_columns); got shape {array.shape}.")
    return array


def _check_fit_inputs(X, Y, X_val, Y_val, groups):
    X = _as_2d(X, "X")
    Y = _as_2d(Y, "Y")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but Y has {Y.shape[0]}.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must be finite.")
    if X_val is not None:
        X_val, Y_val = _as_2d(X_val, "X_val"), _as_2d(Y_val, "Y_val")
        if X_val.shape[1] != X.shape[1] or Y_val.shape[1] != Y.shape[1]:
            raise ValueError("Validation data must have the same columns as the training data.")
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (X.shape[0],):
            raise ValueError(f"groups must have one entry per row ({X.shape[0]}).")
    return X, Y, X_val, Y_val, groups


# Methodology [NR-41] (discussed): mixture mean and variance (law of total variance: within + between). See
#   docs/necessary_reading.md.
def mixture_moments(means: np.ndarray, variances: np.ndarray):
    """
    Mean and variance of an equally weighted mixture (e.g. ensemble members):
    mean of the means, and mean of the variances plus the variance of the
    means (the law of total variance). Inputs have shape (n_members, ...).
    """
    means = np.asarray(means, dtype=float)
    mean = means.mean(axis=0)
    variance = np.asarray(variances, dtype=float).mean(axis=0) + means.var(axis=0)
    return mean, variance


def predictive_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Entropy (nats) of class probabilities along the last axis: total classification uncertainty."""
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-300, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


# Methodology [NR-16] (discussed): BALD / mutual information. See docs/necessary_reading.md.
def mutual_information(probability_samples: np.ndarray) -> np.ndarray:
    """
    Epistemic part of classification uncertainty (the BALD score) from samples
    of class probabilities, shape (n_samples, n_points, n_classes): entropy of
    the mean minus the mean entropy. Zero when every sample agrees.
    """
    samples = np.asarray(probability_samples, dtype=float)
    return np.maximum(predictive_entropy(samples.mean(axis=0)) - predictive_entropy(samples).mean(axis=0), 0.0)


def group_validation_split(n_rows: int, groups, fraction: float, rng: np.random.Generator):
    """
    Split row indices into (train, validation), keeping each group (e.g. a
    simulation run) on one side. Without groups every row is its own group.
    Returns None if there are too few groups to split.
    """
    if groups is None:
        groups = np.arange(n_rows)
    unique = np.unique(groups)
    n_val = int(round(fraction * unique.size))
    if unique.size < 5 or n_val < 1:
        return None
    val_groups = rng.choice(unique, size=n_val, replace=False)
    is_val = np.isin(groups, val_groups)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


# ======================================================================
# Algorithm registry (filled in by the backend modules)
# ======================================================================

REGRESSORS: dict = {}
CLASSIFIERS: dict = {}


def register_algorithm(kind: str, name: str):
    """Class decorator adding an algorithm to the registry under name."""
    table = {"regressor": REGRESSORS, "classifier": CLASSIFIERS}[kind]

    def decorate(cls):
        if name in table and table[name] is not cls:
            raise ValueError(f"A {kind} named '{name}' is already registered.")
        table[name] = cls
        cls.algorithm_name = name
        return cls

    return decorate


# ======================================================================
# Shared base: options, saving
# ======================================================================

class _Algorithm(abc.ABC):
    """Options handling and saving shared by regressors and classifiers."""

    algorithm_name = "base"
    kind = "base"
    #: True if fitting the same data twice gives the same model whatever the seed.
    deterministic = False

    def __init__(self, random_state: Optional[int] = None):
        # Without a seed, draw one now and keep it: different models still differ, but one model uses the same
        # seed for training and every prediction, so its predictions (e.g. MC-dropout means) are repeatable.
        if random_state is None:
            random_state = int(np.random.SeedSequence().generate_state(1)[0])
        self.random_state = random_state
        self.fitted = False

    def get_options(self) -> dict:
        """The constructor options (JSON-able), used to rebuild the algorithm when loading."""
        return {"random_state": self.random_state}

    def _rng(self) -> np.random.Generator:
        return np.random.default_rng(self.random_state)

    def _require_fitted(self):
        if not self.fitted:
            raise RuntimeError(f"{type(self).__name__} has not been fitted yet.")

    # --- saving -----------------------------------------------------------

    def save(self, directory) -> str:
        """
        Save the fitted algorithm into a directory (created if needed): its
        options as JSON, plus its own state files. Returns the directory.
        """
        self._require_fitted()
        directory = os.fspath(directory)
        os.makedirs(directory, exist_ok=True)
        info = {"kind": self.kind, "algorithm": self.algorithm_name, "options": self.get_options(),
                "state": self._state_info()}
        with open(os.path.join(directory, "algorithm.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        self._save_state(directory)
        return directory

    def _state_info(self) -> dict:
        """Small JSON-able facts about the fitted state needed before loading it."""
        return {}

    @abc.abstractmethod
    def _save_state(self, directory: str):
        ...

    @abc.abstractmethod
    def _load_state(self, directory: str, info: dict):
        ...


def load_algorithm(directory):
    """
    Load an algorithm saved with save(). Models saved by scikit-learn or
    SciPy backends are stored with joblib, which, like pickle, can run code
    when loading: only load directories you trust.
    """
    directory = os.fspath(directory)
    with open(os.path.join(directory, "algorithm.json"), "r", encoding="utf-8") as f:
        info = json.load(f)
    table = {"regressor": REGRESSORS, "classifier": CLASSIFIERS}[info["kind"]]
    try:
        cls = table[info["algorithm"]]
    except KeyError:
        raise ValueError(f"Unknown {info['kind']} '{info['algorithm']}' in {directory}.") from None
    model = cls(**info["options"])
    model._load_state(directory, info.get("state", {}))
    model.fitted = True
    return model


# ======================================================================
# Regressor
# ======================================================================

class Regressor(_Algorithm):
    """
    Base class for regression algorithms.

    Subclasses implement _fit and predict_moments (and, if they have natural
    samples such as trees, members or dropout passes, predict_samples).
    """

    kind = "regressor"
    #: True if the algorithm gives an uncertainty by itself (GP variance,
    #: tree spread, dropout or members); False if it needs an ensemble.
    has_uncertainty = True

    def fit(self, X, Y, X_val=None, Y_val=None, groups=None) -> "Regressor":
        """
        Fit to inputs X (n, n_inputs) and normalised targets Y (n, n_outputs).

        Parameters
        ----------
        X_val, Y_val : arrays, optional
            Validation data (e.g. for early stopping).
        groups : array of shape (n,), optional
            Group label per row (e.g. run ID), so any internal splitting or
            resampling keeps whole groups together.
        """
        X, Y, X_val, Y_val, groups = _check_fit_inputs(X, Y, X_val, Y_val, groups)
        if np.all(np.isnan(Y), axis=0).any():
            raise ValueError("Every output needs at least one non-missing target.")
        self.n_inputs, self.n_outputs = X.shape[1], Y.shape[1]
        self._fit(X, Y, X_val, Y_val, groups)
        self.fitted = True
        return self

    @abc.abstractmethod
    def _fit(self, X, Y, X_val, Y_val, groups):
        ...

    def _check_predict_input(self, X) -> np.ndarray:
        self._require_fitted()
        X = _as_2d(X, "X")
        if X.shape[1] != self.n_inputs:
            raise ValueError(f"X has {X.shape[1]} columns; the model was fitted on {self.n_inputs}.")
        return X

    @abc.abstractmethod
    def predict_moments(self, X):
        """Mean and epistemic variance, each of shape (n, n_outputs), in normalised units."""

    def predict(self, X) -> np.ndarray:
        """Mean prediction, shape (n, n_outputs), in normalised units."""
        return self.predict_moments(X)[0]

    def predict_samples(self, X, n_samples: int = 100, rng=None) -> np.ndarray:
        """
        Samples of the prediction, shape (n_samples, n, n_outputs). The default
        draws independent normal samples from predict_moments; algorithms with
        natural samples (members, trees, dropout passes) override this.
        """
        mean, variance = self.predict_moments(X)
        rng = np.random.default_rng(rng)
        return mean + np.sqrt(variance) * rng.standard_normal((n_samples,) + mean.shape)

    def _state_info(self) -> dict:
        return {"n_inputs": self.n_inputs, "n_outputs": self.n_outputs}

    def _restore_shape(self, info: dict):
        self.n_inputs, self.n_outputs = int(info["n_inputs"]), int(info["n_outputs"])


# ======================================================================
# Classifier
# ======================================================================

class Classifier(_Algorithm):
    """
    Base class for classification algorithms. Classes are integer indices
    0 .. n_classes - 1; classes absent from the training data get probability
    0. Subclasses implement _fit and _predict_proba (and, where they can,
    _predict_proba_samples).
    """

    kind = "classifier"
    has_uncertainty = True

    def fit(self, X, labels, n_classes: int, X_val=None, labels_val=None, groups=None) -> "Classifier":
        """
        Fit to inputs X (n, n_inputs) and integer class labels (n,).

        Parameters
        ----------
        n_classes : int
            Total number of classes, including any absent from the data.
        """
        X = _as_2d(X, "X")
        labels = np.asarray(labels)
        if labels.shape != (X.shape[0],) or labels.dtype.kind not in "iu":
            raise ValueError("labels must be an integer array with one entry per row of X.")
        if labels.size and (labels.min() < 0 or labels.max() >= n_classes):
            raise ValueError(f"labels must be in [0, {n_classes}).")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must be finite.")
        if X_val is not None:
            X_val, labels_val = _as_2d(X_val, "X_val"), np.asarray(labels_val)
        if groups is not None:
            groups = np.asarray(groups)
            if groups.shape != (X.shape[0],):
                raise ValueError(f"groups must have one entry per row ({X.shape[0]}).")
        self.n_inputs, self.n_classes = X.shape[1], int(n_classes)
        present = np.unique(labels)
        self._constant_class = None
        if present.size == 1:
            warnings.warn(
                f"Only class {int(present[0])} occurs in the training data; the classifier will always "
                "predict it.", EmulatorWarning,
            )
            self._constant_class = int(present[0])
        else:
            self._fit(X, labels, X_val, labels_val, groups)
        self.fitted = True
        return self

    @abc.abstractmethod
    def _fit(self, X, labels, X_val, labels_val, groups):
        ...

    def _check_predict_input(self, X) -> np.ndarray:
        self._require_fitted()
        X = _as_2d(X, "X")
        if X.shape[1] != self.n_inputs:
            raise ValueError(f"X has {X.shape[1]} columns; the model was fitted on {self.n_inputs}.")
        return X

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities, shape (n, n_classes)."""
        X = self._check_predict_input(X)
        if self._constant_class is not None:
            out = np.zeros((X.shape[0], self.n_classes))
            out[:, self._constant_class] = 1.0
            return out
        return self._predict_proba(X)

    def predict(self, X) -> np.ndarray:
        """Most probable class index per row."""
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_proba_samples(self, X, n_samples: int = 100, rng=None) -> Optional[np.ndarray]:
        """
        Samples of the class probabilities, shape (n_samples, n, n_classes),
        from members, trees or dropout passes; None if the algorithm has none.
        """
        X = self._check_predict_input(X)
        if self._constant_class is not None:
            return self.predict_proba(X)[np.newaxis]
        return self._predict_proba_samples(X, n_samples, rng)

    @abc.abstractmethod
    def _predict_proba(self, X) -> np.ndarray:
        ...

    def _predict_proba_samples(self, X, n_samples, rng):
        return None

    def uncertainty(self, X, n_samples: int = 100, rng=None) -> dict:
        """
        Classification uncertainty per row: "entropy" of the mean probabilities
        (total) and, when samples are available, "mutual_information" (the
        epistemic part, useful for active learning).
        """
        samples = self.predict_proba_samples(X, n_samples, rng)
        mean = self.predict_proba(X) if samples is None else samples.mean(axis=0)
        result = {"probabilities": mean, "entropy": predictive_entropy(mean)}
        if samples is not None:
            result["mutual_information"] = mutual_information(samples)
        return result

    def _state_info(self) -> dict:
        return {"n_inputs": self.n_inputs, "n_classes": self.n_classes, "constant_class": self._constant_class}

    def _restore_shape(self, info: dict):
        self.n_inputs, self.n_classes = int(info["n_inputs"]), int(info["n_classes"])
        self._constant_class = info.get("constant_class")

    def _full_proba(self, proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
        """Expand probabilities over the classes a model saw to all n_classes."""
        out = np.zeros(proba.shape[:-1] + (self.n_classes,))
        out[..., np.asarray(classes, dtype=int)] = proba
        return out

    @staticmethod
    def _balanced_weights(labels: np.ndarray, n_classes: int) -> np.ndarray:
        """Per-class weights n / (n_present_classes * count), 0 for absent classes."""
        counts = np.bincount(labels, minlength=n_classes).astype(float)
        present = counts > 0
        weights = np.zeros(n_classes)
        weights[present] = labels.size / (present.sum() * counts[present])
        return weights


# ======================================================================
# Ensembles of any algorithm
# ======================================================================

def _bootstrap_rows(n_rows, groups, rng):
    """Bootstrap resample of rows, drawing whole groups (runs) with replacement."""
    if groups is None:
        return rng.integers(0, n_rows, n_rows)
    unique, inverse = np.unique(groups, return_inverse=True)
    rows_of = [np.flatnonzero(inverse == g) for g in range(unique.size)]
    chosen = rng.integers(0, unique.size, unique.size)
    return np.concatenate([rows_of[g] for g in chosen])


class Ensemble(Regressor):
    """
    An ensemble of independently fitted members of one regression algorithm.
    Its mean and variance are those of the equal mixture of the members
    (mixture_moments), and its samples are the members' samples pooled.

    Parameters
    ----------
    make_member : callable(seed) -> Regressor
        Builds one unfitted member with the given random seed.
    n_members : int
        Number of members (at least 2).
    bootstrap : bool
        Fit each member on a bootstrap resample of whole groups (runs).
        Needed for deterministic algorithms, whose members would otherwise be
        identical; otherwise members differ only through their seeds and use
        all the data, which is better when data are expensive.
    """

    algorithm_name = "ensemble"

    def __init__(self, make_member: Callable[[int], Regressor], n_members: int = 5, bootstrap: bool = False,
                 random_state: Optional[int] = None):
        super().__init__(random_state)
        if int(n_members) < 2:
            raise ValueError("An ensemble needs at least 2 members.")
        self.n_members, self.bootstrap, self.make_member = int(n_members), bool(bootstrap), make_member
        probe = make_member(0)
        if probe.deterministic and not self.bootstrap:
            raise ValueError(
                f"{type(probe).__name__} is deterministic, so ensemble members fitted on the same data would be "
                "identical and give no uncertainty; use bootstrap=True."
            )
        self.has_uncertainty = True
        self.members = []

    def _fit(self, X, Y, X_val, Y_val, groups):
        seeds = np.random.SeedSequence(self.random_state).generate_state(self.n_members)
        rng = self._rng()
        self.members = []
        for seed in seeds:
            member = self.make_member(int(seed))
            if self.bootstrap:
                rows = _bootstrap_rows(X.shape[0], groups, rng)
                member.fit(X[rows], Y[rows], X_val, Y_val, None if groups is None else groups[rows])
            else:
                member.fit(X, Y, X_val, Y_val, groups)
            self.members.append(member)

    def predict_moments(self, X):
        X = self._check_predict_input(X)
        moments = [m.predict_moments(X) for m in self.members]
        return mixture_moments([m[0] for m in moments], [m[1] for m in moments])

    def predict_samples(self, X, n_samples: int = 100, rng=None):
        X = self._check_predict_input(X)
        per_member = max(1, math.ceil(n_samples / self.n_members))
        rng = np.random.default_rng(rng)
        pooled = np.concatenate([m.predict_samples(X, per_member, rng) for m in self.members])
        return pooled[:n_samples] if pooled.shape[0] >= n_samples else pooled

    def save(self, directory) -> str:
        self._require_fitted()
        directory = os.fspath(directory)
        os.makedirs(directory, exist_ok=True)
        for i, member in enumerate(self.members):
            member.save(os.path.join(directory, f"member_{i}"))
        info = {"kind": "regressor_ensemble", "n_members": self.n_members, "bootstrap": self.bootstrap,
                "random_state": self.random_state, "state": Regressor._state_info(self)}
        with open(os.path.join(directory, "ensemble.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        return directory

    def _save_state(self, directory):  # handled by save()
        pass

    def _load_state(self, directory, info):  # handled by load_ensemble()
        pass


class EnsembleClassifier(Classifier):
    """An ensemble of classifiers; probabilities are averaged and the members' probabilities are its samples."""

    algorithm_name = "ensemble"

    def __init__(self, make_member: Callable[[int], Classifier], n_members: int = 5, bootstrap: bool = False,
                 random_state: Optional[int] = None):
        super().__init__(random_state)
        if int(n_members) < 2:
            raise ValueError("An ensemble needs at least 2 members.")
        self.n_members, self.bootstrap, self.make_member = int(n_members), bool(bootstrap), make_member
        probe = make_member(0)
        if probe.deterministic and not self.bootstrap:
            raise ValueError(
                f"{type(probe).__name__} is deterministic, so ensemble members fitted on the same data would be "
                "identical; use bootstrap=True."
            )
        self.members = []

    def _fit(self, X, labels, X_val, labels_val, groups):
        seeds = np.random.SeedSequence(self.random_state).generate_state(self.n_members)
        rng = self._rng()
        self.members = []
        for seed in seeds:
            member = self.make_member(int(seed))
            if self.bootstrap:
                rows = _bootstrap_rows(X.shape[0], groups, rng)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", EmulatorWarning)  # a resample may miss a class
                    member.fit(X[rows], labels[rows], self.n_classes, X_val, labels_val,
                               None if groups is None else groups[rows])
            else:
                member.fit(X, labels, self.n_classes, X_val, labels_val, groups)
            self.members.append(member)

    def _predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.members], axis=0)

    def _predict_proba_samples(self, X, n_samples, rng):
        return np.stack([m.predict_proba(X) for m in self.members])

    def save(self, directory) -> str:
        self._require_fitted()
        directory = os.fspath(directory)
        os.makedirs(directory, exist_ok=True)
        for i, member in enumerate(self.members):
            member.save(os.path.join(directory, f"member_{i}"))
        info = {"kind": "classifier_ensemble", "n_members": self.n_members, "bootstrap": self.bootstrap,
                "random_state": self.random_state, "state": Classifier._state_info(self)}
        with open(os.path.join(directory, "ensemble.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        return directory

    def _save_state(self, directory):
        pass

    def _load_state(self, directory, info):
        pass


def load_model(directory):
    """Load a single algorithm or an ensemble saved with save()."""
    directory = os.fspath(directory)
    ensemble_file = os.path.join(directory, "ensemble.json")
    if not os.path.exists(ensemble_file):
        return load_algorithm(directory)
    with open(ensemble_file, "r", encoding="utf-8") as f:
        info = json.load(f)
    members = [load_algorithm(os.path.join(directory, f"member_{i}")) for i in range(info["n_members"])]
    cls = Ensemble if info["kind"] == "regressor_ensemble" else EnsembleClassifier
    model = cls.__new__(cls)
    _Algorithm.__init__(model, info["random_state"])
    model.n_members, model.bootstrap, model.make_member = info["n_members"], info["bootstrap"], None
    model.members = members
    model._restore_shape(info["state"])
    model.fitted = True
    return model


# ======================================================================
# Calibration of the predicted uncertainty
# ======================================================================

CALIBRATION_METHODS = ("quantile", "rms")
#: Fraction of a normal distribution within one standard deviation, erf(1/sqrt(2)).
ONE_SIGMA_COVERAGE = 0.6826894921370859


# Methodology [NR-03] (discussed): std calibration by quantile at coverages (0.683, 0.95), default, or rms. See
#   docs/necessary_reading.md.
class Calibration:
    """
    Per-output factors that rescale a model's predicted std, fitted on
    validation data from z = (y - mean) / std.

    Epistemic estimates from dropout, ensembles or tree spread are usually too
    narrow or too wide; one factor per output is the standard fix. Two ways
    to choose it:

    * "quantile" (default): the fraction ``coverage`` of validation errors
      lies within the calibrated interval of the same normal coverage (with
      the default 0.683, within one calibrated std). Set by typical points,
      so a few very large errors do not inflate everyone's std.
    * "rms": z has unit root-mean-square after calibration. Conservative, but
      dominated by the largest errors when they are heavy-tailed, as
      epistemic errors usually are.

    Attributes
    ----------
    factors : numpy.ndarray
        One factor per output (calibrated std = factor * std).
    method : str
    coverage : float
        The coverage matched by "quantile" (kept for "rms" too, unused).
    """

    def __init__(self, factors, method: str = "quantile", coverage: float = ONE_SIGMA_COVERAGE):
        if method not in CALIBRATION_METHODS:
            raise ValueError(f"Calibration method must be one of {CALIBRATION_METHODS} (got {method!r}).")
        if not 0 < coverage < 1:
            raise ValueError(f"coverage must be between 0 and 1 (got {coverage}).")
        self.factors = np.asarray(factors, dtype=float)
        self.method, self.coverage = method, float(coverage)

    @classmethod
    def fit(cls, mean, std, Y, method: str = "quantile", coverage: float = ONE_SIGMA_COVERAGE) -> "Calibration":
        """
        Fit from validation predictions (mean, std) and targets Y, all of
        shape (n, n_outputs) in normalised units. Missing targets are ignored.

        Raises
        ------
        ValueError
            If an output has no usable validation points or zero predicted
            uncertainty everywhere (e.g. an algorithm without uncertainty),
            or its errors are all exactly zero.
        """
        calibration = cls(np.ones(1), method, coverage)  # checks the arguments
        mean, std, Y = (_as_2d(a, name) for a, name in ((mean, "mean"), (std, "std"), (Y, "Y")))
        target = NormalDist().inv_cdf(0.5 + coverage / 2)  # |z| quantile of a unit normal
        factors = np.empty(Y.shape[1])
        for k in range(Y.shape[1]):
            ok = ~np.isnan(Y[:, k]) & (std[:, k] > 0)
            if not ok.any():
                raise ValueError(
                    f"Output {k}: no validation points with a non-zero predicted std; cannot calibrate "
                    "(does the algorithm give an uncertainty?)."
                )
            z = np.abs(Y[ok, k] - mean[ok, k]) / std[ok, k]
            if method == "rms":
                factor = float(np.sqrt(np.mean(z * z)))
            else:
                factor = float(np.quantile(z, coverage)) / target
            if not factor > 0:
                raise ValueError(f"Output {k}: the validation errors are all zero; cannot calibrate.")
            factors[k] = factor
        calibration.factors = factors
        return calibration

    def apply(self, std) -> np.ndarray:
        """Calibrated std (same shape as std, last axis = outputs)."""
        return np.asarray(std, dtype=float) * self.factors

    def to_dict(self) -> dict:
        return {"factors": self.factors.tolist(), "method": self.method, "coverage": self.coverage}

    @classmethod
    def from_dict(cls, data: dict) -> "Calibration":
        return cls(np.asarray(data["factors"], dtype=float), data["method"], data["coverage"])


# Methodology [NR-07] (discussed): temperature scaling: optional, off by default, neural networks only. See
#   docs/necessary_reading.md.
class TemperatureScaling:
    """
    Calibration of class probabilities by one temperature T:
    p_k -> p_k^(1/T) / sum_j p_j^(1/T), which is softmax(logits / T) for a
    network. T > 1 softens overconfident probabilities, T < 1 sharpens them.
    Fitted by minimising the negative log-likelihood of validation labels.
    The most probable class never changes, and classes with probability 0
    keep it.
    """

    def __init__(self, temperature: float = 1.0):
        if not temperature > 0:
            raise ValueError(f"temperature must be positive (got {temperature}).")
        self.temperature = float(temperature)

    @staticmethod
    def _scale(probabilities, temperature):
        p = np.asarray(probabilities, dtype=float)
        with np.errstate(divide="ignore"):
            log_p = np.log(p) / temperature
        log_p -= np.max(log_p, axis=-1, keepdims=True)
        q = np.exp(log_p)
        return q / q.sum(axis=-1, keepdims=True)

    @classmethod
    def fit(cls, probabilities, labels) -> "TemperatureScaling":
        """
        Fit from validation probabilities (n, n_classes) and integer labels (n,).
        The temperature is searched between 0.05 and 20.
        """
        from scipy.optimize import minimize_scalar

        p = np.asarray(probabilities, dtype=float)
        labels = np.asarray(labels, dtype=int)
        if p.ndim != 2 or labels.shape != (p.shape[0],) or p.shape[0] == 0:
            raise ValueError("TemperatureScaling.fit needs probabilities (n, n_classes) and n labels, n > 0.")
        rows = np.arange(labels.size)

        def nll(log_t):
            q = cls._scale(p, math.exp(log_t))[rows, labels]
            return -float(np.mean(np.log(np.clip(q, 1e-12, 1.0))))

        best = minimize_scalar(nll, bounds=(math.log(0.05), math.log(20.0)), method="bounded")
        return cls(math.exp(best.x))

    def apply(self, probabilities) -> np.ndarray:
        """Calibrated probabilities (any shape, classes on the last axis)."""
        if self.temperature == 1.0:
            return np.asarray(probabilities, dtype=float)
        return self._scale(probabilities, self.temperature)

    def to_dict(self) -> dict:
        return {"temperature": self.temperature}

    @classmethod
    def from_dict(cls, data: dict) -> "TemperatureScaling":
        return cls(float(data["temperature"]))


PROBABILITY_CALIBRATIONS = ("platt", "isotonic")


# Methodology [NR-07] (discussed): Platt and isotonic probability calibration, one-vs-rest, renormalised. See
#   docs/necessary_reading.md.
class ProbabilityCalibration:
    """
    Calibration of class probabilities for any classifier, one class at a
    time against the rest, then renormalised:

        q_k = f_k(p_k),   p'_k = q_k / sum_j q_j,

    where p_k is the classifier's probability of class k, f_k a monotone map
    fitted on calibration rows (does the true class equal k?), and p'_k the
    calibrated probability. Two choices of f_k:

    * "platt": f_k(p) = 1 / (1 + exp(-(a_k * logit(p) + b_k))), logistic
      regression on the logit of p (Platt 1999); two numbers per class, so
      it needs few rows.
    * "isotonic": f_k is a non-decreasing step function fitted by isotonic
      regression (Zadrozny & Elkan 2002); more flexible, needs more rows.

    Classes the classifier gives probability 0 keep it. A class with no
    positive (or no negative) calibration rows keeps f_k(p) = p. Unlike
    temperature scaling, renormalisation can change the most probable class
    where two classes are close.
    """

    def __init__(self, method: str, maps: list):
        if method not in PROBABILITY_CALIBRATIONS:
            raise ValueError(f"method must be one of {PROBABILITY_CALIBRATIONS} (got {method!r}).")
        self.method, self.maps = method, maps  # one entry per class: None (identity) or the fitted map

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return np.log(p) - np.log1p(-p)

    @classmethod
    def fit(cls, probabilities, labels, method: str = "platt") -> "ProbabilityCalibration":
        """Fit from calibration probabilities (n, n_classes) and integer labels (n,)."""
        if method not in PROBABILITY_CALIBRATIONS:
            raise ValueError(f"method must be one of {PROBABILITY_CALIBRATIONS} (got {method!r}).")
        p = np.asarray(probabilities, dtype=float)
        labels = np.asarray(labels, dtype=int)
        if p.ndim != 2 or labels.shape != (p.shape[0],) or p.shape[0] == 0:
            raise ValueError("ProbabilityCalibration.fit needs probabilities (n, n_classes) and n labels, n > 0.")
        maps = []
        for k in range(p.shape[1]):
            target = (labels == k).astype(float)
            if target.min() == target.max():  # all positive or all negative: nothing to fit
                maps.append(None)
                continue
            if method == "platt":
                from sklearn.linear_model import LogisticRegression
                model = LogisticRegression(C=1e6).fit(cls._logit(p[:, k])[:, None], target)
                maps.append({"a": float(model.coef_[0, 0]), "b": float(model.intercept_[0])})
            else:
                from sklearn.isotonic import IsotonicRegression
                model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p[:, k], target)
                maps.append({"x": model.X_thresholds_.tolist(), "y": model.y_thresholds_.tolist()})
        return cls(method, maps)

    def _map(self, k, p):
        m = self.maps[k]
        if m is None:
            return p
        if self.method == "platt":
            return 1.0 / (1.0 + np.exp(-(m["a"] * self._logit(p) + m["b"])))
        return np.interp(p, m["x"], m["y"])

    def apply(self, probabilities) -> np.ndarray:
        """Calibrated probabilities (any shape, classes on the last axis)."""
        p = np.asarray(probabilities, dtype=float)
        q = np.stack([self._map(k, p[..., k]) for k in range(p.shape[-1])], axis=-1)
        q = np.where(p > 0, q, 0.0)
        total = q.sum(axis=-1, keepdims=True)
        return np.where(total > 0, q / np.where(total > 0, total, 1.0), p)

    def to_dict(self) -> dict:
        return {"method": self.method, "maps": self.maps}

    @classmethod
    def from_dict(cls, data: dict) -> "ProbabilityCalibration":
        return cls(data["method"], list(data["maps"]))
