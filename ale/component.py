#!/usr/bin/env python3
"""
EmulatorComponent: one component of the Emulator, covering one combination of
categorical inputs (e.g. one nuclear network).

An EmulatorComponent holds

* one classifier for the class output (when the OutputSet has one), trained
  on every row of the combination, and
* one regressor set for each class that can be emulated: a regressor
  trained only on the rows of that class, with its own fitted output scaling
  and its own calibrations of the predicted uncertainty.

A class can be emulated when its training rows have values for the outputs
and it has at least ``min_runs`` runs. Classes whose rows have no output
values at all (e.g. failed runs) get no regressor by nature and are listed in
``classes_without_outputs``; classes with too few runs are listed in
``skipped_classes`` (active learning can fill them). Which classes an
analysis accepts (e.g. an MCMC that only accepts one class) is decided by
the analysis, not here.

By default every prediction uses a single class: the classifier's most
probable class picks the regressor (classes are never mixed). A class can
also be given explicitly. Points in a class without a regressor get NaN
regression outputs.

Runs and their three roles
--------------------------
A run is one simulation (e.g. one stellar track), identified by its run ID;
it may give many rows. When each row is its own simulation (e.g. one row per
tip-of-the-RGB model), leave run_ids out: every row is then its own run, so
min_runs counts rows and every split is by row. Without run IDs no check can
tell whether the same row was given in two roles; keeping them apart is then
up to the caller.

The EmulatorComponent never splits data itself; it is given whole runs for
each role (the Emulator keeps the splits fixed), and checks, where run IDs
are given, that no run has two roles:

* training runs fit the models;
* validation runs stop training early and calibrate the uncertainty. When a
  class (or, for the classifier, the whole validation set) has at least
  ``min_split_runs`` validation runs, they are split once, by run, into an
  early-stopping half and a calibration half, so the calibration is not
  fitted on the runs that chose the weights. Below that both use every
  validation run.
* test runs are never used for training. The classifier's accuracy, the
  regression errors and the boundary diagnostics are all measured on them.

Classifier gate: with ``min_class_accuracy`` set, regressors are trained only
once the classifier's accuracy on the test runs reaches it.

Calibrations
------------
Each regressor's std is rescaled per output on the calibration runs. With
the default quantile method it keeps one calibration per requested coverage,
by default two:

* 68.3%: 68.3% of calibration errors lie within one calibrated std. Set by
  typical points; for active learning and the stopping test.
* 95%: 95% of calibration errors lie within 1.96 calibrated std. Set by the
  larger errors; for parameter inference.

A single Gaussian cannot match both levels when the errors have heavier tails
than a Gaussian, which epistemic errors usually do, so predictions choose one
(the first coverage by default).

Classes without a regressor
---------------------------
* ``classes_without_outputs``: classes whose training rows have no values
  for one or more outputs (all of them, for e.g. failed runs). Listed with
  the outputs they lack.
* ``skipped_classes``: classes with outputs but fewer than ``min_runs``
  distinct training runs, with their run counts (a warning is given).
* ``missing_classes``: classes with no training rows at all. The classifier
  gives them probability 0, so its uncertainty can never point the active
  learning towards them.

Choosing which classes get regressors
-------------------------------------
``regress_classes`` limits regressors to the listed classes, to save
training time when only some will be used; the others are listed in
``excluded_classes``. Default: every class that can be emulated.

Correlation and distance
------------------------
Each regressor also keeps, from its calibration runs,

* the correlation matrix R of its output errors, so predict can return the
  emulator covariance D R D (see uncertainty.OutputCorrelation), and
* the distances of new runs to its training rows, so predict can flag points
  far from the training data (see uncertainty.TrainingDistance).

The test report checks both on the test runs.

One regressor set for every class
---------------------------------
With ``single_regressor_set=True`` the classifier still decides each point's
class, but one regressor set, trained on the rows of every class that can be
emulated, serves all of them. Suited to algorithms such as random forests,
which can represent jumps between classes by themselves. Points in a class
it does not cover (no outputs, excluded) still get NaN outputs.

Class probabilities
-------------------
``probability_calibration`` (off by default) calibrates the class
probabilities on the calibration runs:

* "temperature": one temperature (algorithms.TemperatureScaling), neural
  networks only. Never changes the most probable class.
* "platt" or "isotonic": per class against the rest, then renormalised
  (algorithms.ProbabilityCalibration), any classifier. Can change the most
  probable class where two are close.

``probability_calibration_rows="boundary"`` fits it on the calibration rows
near class boundaries only (within ``boundary_window`` rows of a track's
class change), where the probabilities matter most. classifier_calibration
measures how well calibrated they are (expected calibration error), overall
and near boundaries; the test report includes it.

Units
-----
Inputs are parameter values (columns in ``inputs`` order), encoded with
ParameterSet.encode. Regression outputs are physical values (columns in
``outputs.regression_names`` order). Predicted means are returned in
physical units; for log-space outputs that is 10**(mean of log10), i.e. the
median. Predicted standard deviations, and every diagnostic, are in the
transformed space: physical units for linear outputs, dex for log-space
outputs.
"""

from __future__ import annotations

import json
import os
import types
import warnings
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Mapping, Optional, Sequence, Union

import numpy as np

from .algorithms import (
    CALIBRATION_METHODS, ONE_SIGMA_COVERAGE, Calibration, EmulatorWarning, ProbabilityCalibration,
    TemperatureScaling, load_model, make_classifier, make_regressor, mutual_information, predictive_entropy,
)
from .output import OutputScaling
from .output_set import OutputSet
from .parameter_set import ParameterSet
from .uncertainty import OutputCorrelation, TrainingDistance, compare_correlations

FORMAT_VERSION = 1
DEFAULT_MIN_RUNS = 100
DEFAULT_MIN_SPLIT_RUNS = 20
DEFAULT_COVERAGES = (ONE_SIGMA_COVERAGE, 0.95)
#: Edges of the classifier-confidence bins used by error_by_confidence.
DEFAULT_CONFIDENCE_BINS = (0.0, 0.5, 0.7, 0.9, 0.99, 1.0)
#: Quantile of the calibration rows' distances above which a point is "far" from the training data.
DEFAULT_DISTANCE_QUANTILE = 0.95
#: Ways to calibrate the class probabilities (None: not calibrated).
PROBABILITY_CALIBRATION_METHODS = ("temperature", "platt", "isotonic")
#: Which calibration rows fit the class-probability calibration.
PROBABILITY_CALIBRATION_ROWS = ("all", "boundary")
#: Rows on each side of a track's class change that count as near the boundary.
DEFAULT_BOUNDARY_WINDOW = 2
#: Fewest near-boundary rows to fit a probability calibration on (else all calibration rows are used).
MIN_BOUNDARY_CALIBRATION_ROWS = 20
#: Equal-width confidence bins for the expected calibration error.
DEFAULT_ECE_BINS = 10
#: Classes below this probability are left out of the between-expert variance.
MIN_EXPERT_PROBABILITY = 1e-6
_Z95 = NormalDist().inv_cdf(0.975)  # 1.95996...: |z| below it holds 95% of a unit normal
_ROW_ID_PREFIX = "\x00row:"         # marks the made-up IDs given to rows when run_ids are left out


# ======================================================================
# Algorithm choice
# ======================================================================

@dataclass(frozen=True)
class ModelSpec:
    """
    Which algorithm to build, and how (see algorithms.make_regressor and
    make_classifier).

    Parameters
    ----------
    name : str
        Algorithm name, e.g. "neural_network", "random_forest".
    n_members : int, optional
        Ensemble size (1 = a single model). Default: 30 for neural networks
        (each with MC dropout: rate 0.2, 20 passes), 1 otherwise.
    bootstrap : bool, optional
        Fit ensemble members on bootstrap resamples of whole runs.
    options : mapping, optional
        Algorithm options (must be JSON-able to save the EmulatorComponent).
    """

    name: str
    n_members: Optional[int] = None
    bootstrap: bool = False
    options: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"ModelSpec needs an algorithm name (got {self.name!r}).")
        if self.n_members is not None and int(self.n_members) < 1:
            raise ValueError("n_members must be at least 1.")
        object.__setattr__(self, "options", types.MappingProxyType(dict(self.options)))

    @classmethod
    def coerce(cls, spec) -> "ModelSpec":
        """Accept a ModelSpec, an algorithm name, or a dict of ModelSpec fields."""
        if isinstance(spec, ModelSpec):
            return spec
        if isinstance(spec, str):
            return cls(spec)
        if isinstance(spec, Mapping):
            return cls(**spec)
        raise TypeError(f"Expected a ModelSpec, an algorithm name or a dict (got {type(spec).__name__}).")

    def _members(self):
        if self.n_members is not None:
            return int(self.n_members)
        if self.name == "neural_network":
            from .algorithms.neural import DEFAULT_MEMBERS
            return int(self.options.get("n_members", DEFAULT_MEMBERS))
        return 1

    def _kwargs(self):
        return {k: v for k, v in self.options.items() if k != "n_members"}

    def build_regressor(self, random_state=None):
        return make_regressor(self.name, self._members(), self.bootstrap, random_state, **self._kwargs())

    def build_classifier(self, random_state=None):
        return make_classifier(self.name, self._members(), self.bootstrap, random_state, **self._kwargs())

    def to_dict(self) -> dict:
        return {"name": self.name, "n_members": self.n_members, "bootstrap": self.bootstrap,
                "options": dict(self.options)}

    @classmethod
    def from_dict(cls, data: dict) -> "ModelSpec":
        return cls(data["name"], data.get("n_members"), bool(data.get("bootstrap", False)),
                   dict(data.get("options", {})))


# ======================================================================
# Fitted pieces and results
# ======================================================================

@dataclass
class RegressorSet:
    """
    The regressor for one class, with its output scaling and calibrations.

    calibrations maps a coverage (or None for the "rms" method) to its
    Calibration, in the order the coverages were requested; empty when the
    regressor could not be calibrated.
    """

    regressor: object
    scalings: list
    calibrations: dict
    n_runs: int
    n_rows: int
    #: True if early stopping and calibration used separate halves of the validation runs.
    split_validation: bool = False
    #: Correlation of the output errors (None without calibration runs or uncertainty).
    correlation: Optional[OutputCorrelation] = None
    #: Distance of points to this regressor's training rows (reference from the calibration runs).
    distance: Optional[TrainingDistance] = None

    @property
    def calibration(self) -> Optional[Calibration]:
        """The primary (first) calibration, or None."""
        return next(iter(self.calibrations.values()), None)


@dataclass
class ComponentPrediction:
    """
    Predictions for n points.

    Attributes
    ----------
    mean : (n, n_outputs) float array
        Physical units (the median for log-space outputs); NaN where
        ``has_regressor`` is False.
    std : (n, n_outputs) float array or None
        Epistemic std in the transformed space (physical units, or dex for
        log-space outputs), with the calibration named by ``coverage``.
    has_regressor : (n,) bool array
        True where the class used has a regressor.
    inputs_in_bounds : (n,) bool array
        True where every input lies within its parameter's bounds (a known
        label for categorical inputs). False means the component is
        extrapolating.
    outputs_within_limits : (n, n_outputs) bool array
        True where a predicted mean lies within its output's physical limits
        (False where there is no prediction).
    class_label : (n,) object array or None
        The class used for each point: the most probable class, or the class
        given to predict.
    class_index : (n,) int array or None
        Position of class_label in the output's categories.
    probabilities : (n, n_classes) float array or None
        Calibrated class probabilities from the classifier.
    classifier_agrees : (n,) bool array or None
        Only when a class was given: True where the classifier's most
        probable class is the given one.
    entropy, mutual_information : (n,) float arrays or None
        Classification uncertainty (if requested): total, and its epistemic
        part (None when the classifier gives no samples).
    coverage : float or None
        The calibration applied to std (None: uncalibrated, or "rms").
    between_expert_variance : (n, n_outputs) float array or None
        If requested: how far apart the experts of the probable classes are,
        in the transformed space squared (see EmulatorComponent.predict).
    covariance : (n, n_outputs, n_outputs) float array or None
        If requested: the emulator covariance D R D in the transformed space,
        with D the calibrated stds and R the regressor's error correlation;
        NaN where there is no prediction.
    correlated : (n,) bool array or None
        With covariance: True where the regressor used has a fitted R (where
        False, R is taken as the identity, i.e. independent errors).
    distance_to_training : (n,) float array or None
        Distance from each point to the nearest training row of the
        regressor used, in the encoded unit box (NaN where no prediction).
    distance_ratio : (n,) float array or None
        distance_to_training over the median distance of new (calibration)
        runs to the training rows: about 1 is typical, much larger is far
        (NaN without a reference).
    near_training : (n,) bool array or None
        True where distance_to_training is within the distances of 95% of
        new runs (False where far, or where there is no reference).
    """

    mean: np.ndarray
    std: Optional[np.ndarray]
    has_regressor: np.ndarray
    inputs_in_bounds: np.ndarray
    outputs_within_limits: Optional[np.ndarray] = None
    class_label: Optional[np.ndarray] = None
    class_index: Optional[np.ndarray] = None
    probabilities: Optional[np.ndarray] = None
    classifier_agrees: Optional[np.ndarray] = None
    entropy: Optional[np.ndarray] = None
    mutual_information: Optional[np.ndarray] = None
    coverage: Optional[float] = None
    between_expert_variance: Optional[np.ndarray] = None
    covariance: Optional[np.ndarray] = None
    correlated: Optional[np.ndarray] = None
    distance_to_training: Optional[np.ndarray] = None
    distance_ratio: Optional[np.ndarray] = None
    near_training: Optional[np.ndarray] = None


def _warn(message: str):
    warnings.warn(message, EmulatorWarning, stacklevel=3)


def _json_safe(value):
    """Convert numpy arrays and scalars inside nested dicts/lists to plain Python."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _stable_bit(seed, run_id) -> bool:
    """A fixed pseudo-random bit for a run ID: the same in every session and process."""
    import hashlib
    value = run_id.item() if isinstance(run_id, np.generic) else run_id
    digest = hashlib.sha256(f"{seed}|{type(value).__name__}|{value}".encode()).digest()
    return bool(digest[0] & 1)


def _synthetic(ids) -> bool:
    """True for the made-up IDs given to rows when run_ids are left out."""
    return ids.size > 0 and isinstance(ids[0], str) and ids[0].startswith(_ROW_ID_PREFIX)


def _summary_stats(values) -> dict:
    """Median, 90th percentile and maximum of the finite values (NaN if none)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"median": float("nan"), "p90": float("nan"), "max": float("nan")}
    return {"median": float(np.median(values)), "p90": float(np.percentile(values, 90)),
            "max": float(np.max(values))}


# ======================================================================
# EmulatorComponent
# ======================================================================

# Methodology [NR-08] (discussed): mixture of experts: a classifier routes each point to its class's regressor set (or
#   classifier=None, one set). See docs/necessary_reading.md.
class EmulatorComponent:
    """
    One component of the Emulator, covering one combination of categorical
    inputs: a classifier plus one regressor set per class that can be
    emulated (see the module docstring).

    Parameters
    ----------
    inputs : ParameterSet
        The ML inputs of this combination, in column order (normally the
        numeric inputs; categorical ones are one-hot encoded if present).
    outputs : OutputSet
        Regression outputs and, optionally, one class output.
    regressor, classifier : ModelSpec, str or dict, optional
        Algorithms to use. Default "neural_network" for both. classifier=None
        trains no classifier: one regressor covers every point (no mixture of
        experts); class labels are then not needed, and training rows with
        no output values are dropped.
    min_runs : int, optional
        Minimum number of distinct training runs a class needs to get a
        regressor (rows, without run IDs). Default 100.
    min_class_accuracy : float, optional
        Accuracy the classifier must reach on the test runs before any
        regressor is trained. Default None (no gate).
    class_accuracy_metric : {"overall", "per_class"}, optional
        What min_class_accuracy is compared with: the overall accuracy
        (default), or the worst class's min(recall, precision) over the
        classes present in the test runs, which an imbalanced class cannot
        hide behind a large one.
    calibration : {"quantile", "rms"}, optional
        How the regressors' uncertainty is calibrated (see
        algorithms.Calibration). Default "quantile".
    coverages : float or sequence of floats, optional
        The coverages "quantile" calibration matches, one calibration each;
        the first is used unless a prediction asks for another. Default
        (0.683, 0.95). Ignored by "rms", which keeps a single calibration.
    min_split_runs : int, optional
        Validation runs a class needs before its validation runs are split
        into separate early-stopping and calibration halves. Default 20.
    probability_calibration : {None, "temperature", "platt", "isotonic"}, optional
        Calibrate the class probabilities on the calibration runs (see the
        module docstring). "temperature" is for neural-network classifiers
        only. Default None.
    probability_calibration_rows : {"all", "boundary"}, optional
        Fit that calibration on all calibration rows, or only on those near
        class boundaries (needs run IDs, with each run's rows in track order;
        falls back to all rows, with a warning, when fewer than 20 are near a
        boundary). Default "all".
    boundary_window : int, optional
        Rows on each side of a track's class change that count as near the
        boundary, for the calibration rows and the calibration check.
        Default 2.
    single_regressor_set : bool, optional
        One regressor set for every class that can be emulated, instead of
        one per class (needs a classifier). Default False.
    regress_classes : sequence of class labels, optional
        Train regressors only for these classes (to save training time when
        the others will not be used). Default None: every class that can be
        emulated. Needs a classifier.
    distance_quantile : float, optional
        A point is near the training data when its distance is within this
        quantile of the calibration runs' distances. Default 0.95.
    boundary_groups : sequence of sequences of class labels, optional
        Groups of classes that join continuously (e.g. [["MS", "SGB",
        "RGB"]]). When given, the test report checks the experts' agreement
        across these boundaries only (boundary_consistency); otherwise it
        summarises every boundary without a verdict (boundary_crossings).
    label : dict, optional
        The combination this component covers, e.g. {"network": "pp_cno"}
        (JSON-able; used in messages and reports).
    random_state : int, optional
        Seed for every algorithm built and for the validation split.
    """

    def __init__(self, inputs: ParameterSet, outputs: OutputSet,
                 regressor: Union[ModelSpec, str, dict] = "neural_network",
                 classifier: Union[ModelSpec, str, dict, None] = "neural_network",
                 min_runs: int = DEFAULT_MIN_RUNS, min_class_accuracy: Optional[float] = None,
                 class_accuracy_metric: str = "overall",
                 calibration: str = "quantile", coverages: Union[float, Sequence[float]] = DEFAULT_COVERAGES,
                 min_split_runs: int = DEFAULT_MIN_SPLIT_RUNS, probability_calibration: Optional[str] = None,
                 probability_calibration_rows: str = "all", boundary_window: int = DEFAULT_BOUNDARY_WINDOW,
                 single_regressor_set: bool = False,
                 regress_classes: Optional[Sequence] = None,
                 distance_quantile: float = DEFAULT_DISTANCE_QUANTILE, boundary_groups: Optional[Sequence] = None,
                 label: Optional[dict] = None, random_state: Optional[int] = None):
        if not isinstance(inputs, ParameterSet) or len(inputs) == 0:
            raise TypeError("inputs must be a non-empty ParameterSet.")
        if not isinstance(outputs, OutputSet) or len(outputs) == 0:
            raise TypeError("outputs must be a non-empty OutputSet.")
        if int(min_runs) < 1:
            raise ValueError("min_runs must be at least 1.")
        if int(min_split_runs) < 2:
            raise ValueError("min_split_runs must be at least 2 (one run for each half).")
        if min_class_accuracy is not None and not 0 <= min_class_accuracy <= 1:
            raise ValueError(f"min_class_accuracy must be between 0 and 1 (got {min_class_accuracy}).")
        if calibration not in CALIBRATION_METHODS:
            raise ValueError(f"calibration must be one of {CALIBRATION_METHODS} (got {calibration!r}).")
        coverages = (float(coverages),) if np.ndim(coverages) == 0 else tuple(float(c) for c in coverages)
        if not coverages or any(not 0 < c < 1 for c in coverages):
            raise ValueError(f"coverages must be one or more values between 0 and 1 (got {coverages}).")
        if len(set(np.round(coverages, 9))) != len(coverages):
            raise ValueError(f"coverages must not repeat (got {coverages}).")
        self.inputs, self.outputs = inputs, outputs
        self.regressor_spec = ModelSpec.coerce(regressor)
        use_classifier = outputs.class_output is not None and classifier is not None
        self.classifier_spec = ModelSpec.coerce(classifier) if use_classifier else None
        if probability_calibration is not None and probability_calibration not in PROBABILITY_CALIBRATION_METHODS:
            raise ValueError(f"probability_calibration must be None or one of {PROBABILITY_CALIBRATION_METHODS} "
                             f"(got {probability_calibration!r}).")
        if (probability_calibration == "temperature" and self.classifier_spec is not None
                and self.classifier_spec.name != "neural_network"):
            raise ValueError(f"probability_calibration='temperature' is for neural-network classifiers only "
                             f"(classifier is {self.classifier_spec.name!r}); use 'platt' or 'isotonic'.")
        self.probability_calibration = probability_calibration if self.classifier_spec is not None else None
        if probability_calibration_rows not in PROBABILITY_CALIBRATION_ROWS:
            raise ValueError(f"probability_calibration_rows must be one of {PROBABILITY_CALIBRATION_ROWS} "
                             f"(got {probability_calibration_rows!r}).")
        self.probability_calibration_rows = probability_calibration_rows
        if int(boundary_window) < 1:
            raise ValueError(f"boundary_window must be at least 1 (got {boundary_window}).")
        self.boundary_window = int(boundary_window)
        if single_regressor_set and self.classifier_spec is None:
            raise ValueError("single_regressor_set needs a classifier (without one there is a single set already).")
        self.single_regressor_set = bool(single_regressor_set)
        if regress_classes is not None:
            if self.classifier_spec is None:
                raise ValueError("regress_classes needs a classifier (a class output, and classifier not None).")
            requested = np.asarray(list(regress_classes), dtype=object)
            if requested.size == 0:
                raise ValueError("regress_classes must name at least one class (or be None for all).")
            index = np.unique(np.asarray(outputs.class_output.to_index(requested), dtype=int))  # unknown labels raise
            regress_classes = tuple(outputs.class_output.categories[i] for i in index)
        self.regress_classes = regress_classes
        if not 0 < distance_quantile < 1:
            raise ValueError(f"distance_quantile must be between 0 and 1 (got {distance_quantile}).")
        self.distance_quantile = float(distance_quantile)
        if boundary_groups is not None:
            if self.classifier_spec is None:
                raise ValueError("boundary_groups needs a classifier (a class output, and classifier not None).")
            self._group_pairs(boundary_groups)  # checks the labels
            boundary_groups = tuple(tuple(dict.fromkeys(group)) for group in boundary_groups)
        self.boundary_groups = boundary_groups
        self.min_runs = int(min_runs)
        self.min_class_accuracy = None if min_class_accuracy is None else float(min_class_accuracy)
        if class_accuracy_metric not in ("overall", "per_class"):
            raise ValueError(f"class_accuracy_metric must be 'overall' or 'per_class' (got {class_accuracy_metric!r}).")
        self.class_accuracy_metric = class_accuracy_metric
        self.calibration, self.coverages = calibration, coverages
        self.min_split_runs = int(min_split_runs)
        self.label = dict(label) if label else {}
        self.random_state = random_state
        self._reset_classifier()
        self._reset_regressors()

    def _reset_classifier(self):
        self._test_runs = set()
        self.classifier = None
        self.class_calibration = None  # TemperatureScaling or ProbabilityCalibration, when fitted
        self.classifier_split_validation = False
        self.class_runs: dict = {}         # class label -> distinct training runs with that class
        self.class_rows: dict = {}         # class label -> training rows with that class
        self.classifier_test: Optional[dict] = None
        self._used_runs = {"training": set(), "validation": set()}

    def _reset_regressors(self):
        self.regressor_sets: dict = {}     # set key -> RegressorSet; keys are class indices, or None for one set
        self.covered: dict = {}            # class index -> key of the regressor set that serves it
        self.skipped_classes: dict = {}    # class label -> its run count, when below min_runs
        self.classes_without_outputs: dict = {}  # class label -> the outputs its training rows have no values for
        self.excluded_classes: tuple = ()  # classes left out by regress_classes
        self.test_report: Optional[dict] = None
        self.regressors_fitted = False

    # ------------------------------------------------------------------
    # Descriptions
    # ------------------------------------------------------------------

    @property
    def class_output(self):
        return self.outputs.class_output

    @property
    def has_classifier(self) -> bool:
        """True when classes are emulated: the OutputSet has a class output and classifier is not None."""
        return self.class_output is not None and self.classifier_spec is not None

    @property
    def name(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.label.items()) or "component"

    @property
    def classifier_fitted(self) -> bool:
        return self.classifier is not None

    @property
    def classifier_passed(self) -> Optional[bool]:
        """
        Whether the classifier met min_class_accuracy on the test runs: None
        if there is no gate (or no classifier), or it has not been tested.
        """
        if not self.has_classifier or self.min_class_accuracy is None or self.classifier_test is None:
            return None
        return self._gate_value(self.classifier_test) >= self.min_class_accuracy

    # Methodology [NR-06] (discussed): classifier gate: overall accuracy or the worst class's min(recall, precision)
    #   (imbalanced classes). See docs/necessary_reading.md.
    def _gate_value(self, result) -> float:
        """The number min_class_accuracy is compared with (see class_accuracy_metric)."""
        if self.class_accuracy_metric == "overall":
            return float(result["accuracy"])
        worst = [min(r, result.get("precision", {}).get(c, r)) for c, r in result["recall"].items()]
        return float(min(worst)) if worst else float("nan")

    @property
    def fitted(self) -> bool:
        """True once predictions can be made (the classifier, and regressors where there are any)."""
        return (self.classifier_fitted or not self.has_classifier) and (self.regressors_fitted or self.has_classifier)

    @property
    def status(self) -> str:
        """
        "unfitted", "classifier only" (awaiting its test or the regressors),
        "classifier below threshold" or "fitted".
        """
        if self.has_classifier and not self.classifier_fitted:
            return "unfitted"
        if self.regressors_fitted:
            return "fitted"
        if self.classifier_passed is False:
            return "classifier below threshold"
        return "classifier only" if self.has_classifier else "unfitted"

    @property
    def missing_classes(self) -> tuple:
        """Classes with no rows in the training data (the classifier gives them probability 0)."""
        if not self.has_classifier or not self.classifier_fitted:
            return ()
        return tuple(c for c in self.class_output.categories if self.class_rows.get(c, 0) == 0)

    @property
    def fitted_classes(self) -> tuple:
        """Classes that have a regressor."""
        if not self.has_classifier:
            return ()
        return tuple(self.class_output.categories[i] for i in sorted(self.covered))

    def summary(self) -> dict:
        """What was trained and how it tested, for reports and for the active learning to act on."""
        return {
            "label": dict(self.label),
            "status": self.status,
            "min_runs": self.min_runs,
            "min_class_accuracy": self.min_class_accuracy,
            "class_accuracy_metric": self.class_accuracy_metric,
            "class_runs": dict(self.class_runs),
            "fitted_classes": list(self.fitted_classes),
            "skipped_classes": dict(self.skipped_classes),
            "classes_without_outputs": {c: list(v) for c, v in self.classes_without_outputs.items()},
            "excluded_classes": list(self.excluded_classes),
            "missing_classes": list(self.missing_classes),
            "classifier_test": None if self.classifier_test is None else dict(self.classifier_test),
            "single_regressor_set": self.single_regressor_set,
            "probability_calibration": self.probability_calibration if self.class_calibration is not None else None,
        }

    def __repr__(self):
        return (f"EmulatorComponent({self.name}; {len(self.inputs)} inputs, {len(self.outputs.regression_outputs)} "
                f"regression outputs, regressor={self.regressor_spec.name!r}; {self.status})")

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------

    def _encode(self, values, what="values") -> np.ndarray:
        X = self.inputs.encode(values)
        if X.ndim == 1:
            X = X[np.newaxis, :]
        if not np.all(np.isfinite(X)):
            raise ValueError(f"{self.name}: {what} must be finite.")
        return X

    def inputs_in_bounds(self, values) -> np.ndarray:
        """
        True for each point whose every input lies within its parameter's
        bounds (continuous and discrete) or is a known label (categorical).
        """
        array, _ = self.inputs._as_values(values)
        ok = np.ones(array.shape[0], dtype=bool)
        for j, p in enumerate(self.inputs):
            column = self.inputs._column(array, j)
            ok &= np.asarray(p.contains(column) if p.is_categorical else p.in_bounds(column), dtype=bool)
        return ok

    def _check_bounds(self, values, warn):
        inside = self.inputs_in_bounds(values)
        if warn and not inside.all():
            _warn(f"{self.name}: {int((~inside).sum())} of {inside.size} point(s) lie outside the input bounds; "
                  "predictions there are extrapolations (see inputs_in_bounds).")
        return inside

    def _targets(self, Y, n_rows, what):
        n_out = len(self.outputs.regression_outputs)
        if n_out == 0:
            return np.empty((n_rows, 0))
        if Y is None:
            raise ValueError(f"{self.name}: {what} regression targets are required.")
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1 and n_out == 1:
            Y = Y[:, np.newaxis]
        if Y.shape != (n_rows, n_out):
            raise ValueError(f"{self.name}: {what} targets must have shape ({n_rows}, {n_out}) for "
                             f"{list(self.outputs.regression_names)}; got {Y.shape}.")
        return Y

    def _class_indices(self, labels, n_rows, what):
        if not self.has_classifier:
            return None
        if labels is None:
            raise ValueError(f"{self.name}: {what} class labels for '{self.class_output.name}' are required.")
        labels = np.asarray(labels, dtype=object).ravel()
        if labels.shape != (n_rows,):
            raise ValueError(f"{self.name}: {what} labels need one entry per row ({n_rows}).")
        return np.asarray(self.class_output.to_index(labels), dtype=int)

    def _run_ids(self, run_ids, n_rows, what):
        """
        The run ID of each row. Without run_ids every row is its own run: it
        gets a made-up ID, unique within its role, that is never recorded.
        """
        if run_ids is None:
            return np.array([f"{_ROW_ID_PREFIX}{what}:{i}" for i in range(n_rows)], dtype=object)
        run_ids = np.asarray(run_ids).ravel()
        if run_ids.shape != (n_rows,):
            raise ValueError(f"{self.name}: {what} run_ids need one entry per row ({n_rows}).")
        return run_ids

    def _check_disjoint(self, run_ids, role, against):
        if _synthetic(run_ids):
            return
        for other in against:
            shared = set(np.unique(run_ids).tolist()) & self._used_runs[other]
            if shared:
                example = sorted(shared, key=str)[:3]
                raise ValueError(f"{self.name}: {len(shared)} {role} run(s) were also used as {other} runs "
                                 f"(e.g. {example}); every run must have one role.")

    def _record_runs(self, train_ids, val_ids):
        if not _synthetic(train_ids):
            self._used_runs["training"].update(np.unique(train_ids).tolist())
        if val_ids is not None and not _synthetic(val_ids):
            self._used_runs["validation"].update(np.unique(val_ids).tolist())

    def _record_test_runs(self, run_ids):
        self._test_runs = set() if _synthetic(run_ids) else set(np.unique(run_ids).tolist())

    def _validation(self, val_values, val_Y, val_labels, val_run_ids, need_Y):
        """Encoded validation data, or Nones."""
        if val_values is None:
            return None, None, None, None
        X_val = self._encode(val_values, "validation values")
        n = X_val.shape[0]
        Y_val = self._targets(val_Y, n, "validation") if need_Y else None
        classes_val = self._class_indices(val_labels, n, "validation")
        run_val = self._run_ids(val_run_ids, n, "validation")
        return X_val, Y_val, classes_val, run_val

    # Methodology [NR-04] (discussed): validation runs split by a stable hash into an early-stopping half and a
    #   calibration half once a class has >= 20 runs. See docs/necessary_reading.md.
    def _calibration_half(self, run_val) -> np.ndarray:
        """
        Fixed split of the validation runs: True for rows whose run is in the
        calibration half. Each run's half is set by a stable hash of its run
        ID (and random_state) alone, so it never changes as validation runs
        are added in later rounds, and is the same for the classifier and
        every class. The halves are about equal in size.
        """
        run_val = np.asarray(run_val, dtype=object).ravel()
        seed = 0 if self.random_state is None else self.random_state
        unique = list(dict.fromkeys(run_val.tolist()))
        half = {r: _stable_bit(seed, r) for r in unique}
        return np.fromiter((half[r] for r in run_val.tolist()), dtype=bool, count=run_val.size)

    def _split_rows(self, rows, run_val, half):
        """(early-stopping rows, calibration rows, split?) for the validation rows selected by rows."""
        n_runs = np.unique(run_val[rows]).size
        stop, calibrate = rows & ~half, rows & half
        if n_runs >= self.min_split_runs and stop.any() and calibrate.any():
            return stop, calibrate, True
        return rows, rows, False

    def _seed(self, index):
        states = np.random.SeedSequence(self.random_state).generate_state(index + 1)
        return int(states[index])

    # ------------------------------------------------------------------
    # Fitting the classifier
    # ------------------------------------------------------------------

    def fit_classifier(self, values, run_ids, labels, val_values=None, val_labels=None,
                       val_run_ids=None, warm_start: Optional["EmulatorComponent"] = None) -> "EmulatorComponent":
        """
        Train the classifier (and calibrate its probabilities on validation
        runs). Clears any regressors, which depend on it.

        Parameters
        ----------
        values : (n, n_inputs) array
        run_ids : (n,) array or None
            None: every row is its own run.
        labels : (n,) array of class labels
        val_values, val_labels, val_run_ids : optional
            Validation rows (whole runs not in the training data).
        warm_start : EmulatorComponent, optional
            A previously fitted component (e.g. from the last round): a
            neural-network classifier starts from its classifier's weights.
            Other algorithms always train from scratch.
        """
        if not self.has_classifier:
            raise TypeError(f"{self.name}: there is no classifier (no class output, or classifier=None).")
        self._reset_classifier()
        self._reset_regressors()
        X = self._encode(values, "training values")
        n = X.shape[0]
        run_ids = self._run_ids(run_ids, n, "training")
        classes = self._class_indices(labels, n, "training")
        X_val, _, classes_val, run_val = self._validation(val_values, None, val_labels, val_run_ids, False)
        self._record_runs(run_ids, None)
        if run_val is not None:
            self._check_disjoint(run_val, "validation", ["training"])
        self._record_runs(run_ids, run_val)

        for i, c in enumerate(self.class_output.categories):
            rows = classes == i
            self.class_rows[c] = int(rows.sum())
            self.class_runs[c] = int(np.unique(run_ids[rows]).size)

        self.classifier = self.classifier_spec.build_classifier(self._seed(0))
        if warm_start is not None and hasattr(self.classifier, "warm_start_from"):
            self.classifier.warm_start_from(warm_start.classifier)
        if X_val is None:
            if self.probability_calibration:
                _warn(f"{self.name}: no validation runs, so the class probabilities are not calibrated.")
            self.classifier.fit(X, classes, self.class_output.num_classes, groups=run_ids)
            return self

        half = self._calibration_half(run_val)
        stop, calibrate, split = self._split_rows(np.ones(run_val.size, dtype=bool), run_val, half)
        self.classifier_split_validation = split
        self.classifier.fit(X, classes, self.class_output.num_classes, X_val[stop], classes_val[stop], run_ids)
        if self.probability_calibration:
            rows = calibrate
            if self.probability_calibration_rows == "boundary":
                near = self._near_boundary_rows(classes_val, run_val, self.boundary_window) & calibrate
                if near.sum() >= MIN_BOUNDARY_CALIBRATION_ROWS and np.unique(classes_val[near]).size > 1:
                    rows = near
                else:
                    _warn(f"{self.name}: only {int(near.sum())} calibration row(s) near class boundaries; the class "
                          "probabilities are calibrated on all calibration rows instead.")
            p = self.classifier.predict_proba(X_val[rows])
            if self.probability_calibration == "temperature":
                self.class_calibration = TemperatureScaling.fit(p, classes_val[rows])
            else:
                self.class_calibration = ProbabilityCalibration.fit(p, classes_val[rows], self.probability_calibration)
        return self

    def _near_boundary_rows(self, classes, run_ids, window) -> np.ndarray:
        """
        True for rows within ``window`` rows (along their run, in the order
        given) of a class change: the last ``window`` rows before it and the
        first ``window`` after it. None true without run IDs.
        """
        classes = np.asarray(classes)
        near = np.zeros(classes.size, dtype=bool)
        if classes.size < 2 or _synthetic(np.asarray(run_ids, dtype=object).ravel()):
            return near
        order, inverse = self._ordered_runs(run_ids)
        run_of, class_of = inverse[order], classes[order]
        change = np.flatnonzero((run_of[:-1] == run_of[1:]) & (class_of[:-1] != class_of[1:]))
        marked = np.zeros(classes.size, dtype=bool)
        for d in range(window):
            before, after = change - d, change + 1 + d
            ok = before >= 0
            ok[ok] &= run_of[before[ok]] == run_of[change[ok]]
            marked[before[ok]] = True
            ok = after < classes.size
            ok[ok] &= run_of[after[ok]] == run_of[change[ok] + 1]
            marked[after[ok]] = True
        near[order[marked]] = True
        return near

    @staticmethod
    def _expected_calibration_error(confidence, correct, n_bins) -> dict:
        """See classifier_calibration."""
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        n = confidence.size
        bins, ece, max_gap = [], 0.0, 0.0
        for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            inside = (confidence > lo) & (confidence <= hi)
            if b == 0:
                inside |= confidence == lo
            count = int(inside.sum())
            if count:
                accuracy, mean_confidence = float(np.mean(correct[inside])), float(np.mean(confidence[inside]))
                gap = abs(accuracy - mean_confidence)
                ece += count / n * gap
                max_gap = max(max_gap, gap)
            else:
                accuracy = mean_confidence = float("nan")
            bins.append({"range": [float(lo), float(hi)], "n": count, "accuracy": accuracy,
                         "confidence": mean_confidence})
        return {"ece": float(ece) if n else float("nan"), "max_gap": float(max_gap) if n else float("nan"),
                "n_rows": int(n), "mean_confidence": float(np.mean(confidence)) if n else float("nan"),
                "accuracy": float(np.mean(correct)) if n else float("nan"), "bins": bins}

    # Methodology [NR-07] (discussed): classifier calibration check: expected calibration error, overall and near
    #   boundaries. See docs/necessary_reading.md.
    def classifier_calibration(self, values, labels, run_ids=None, n_bins: int = DEFAULT_ECE_BINS,
                               window: Optional[int] = None) -> dict:
        """
        How well the class probabilities match how often the classifier is
        right: the expected calibration error of its top-class confidence
        (Guo et al. 2017),

            ECE = sum_b (n_b / n) |acc_b - conf_b|,

        where the points are put in n_bins equal-width bins b of their
        confidence c_i = max_k p_k (largest calibrated class probability);
        n_b is the number of points in bin b and n the total; acc_b is the
        fraction of them whose most probable class is their true class; and
        conf_b is their mean confidence. ECE = 0 is perfectly calibrated;
        conf_b > acc_b is overconfidence.

        Reported over all points ("overall") and over the points near class
        boundaries ("near_boundary": within ``window`` rows, default
        boundary_window, of a track's class change; needs run IDs and each
        run's rows in track order, else None). Each has "ece", "max_gap"
        (largest |acc_b - conf_b|), "accuracy", "mean_confidence", "n_rows"
        and the per-bin values.
        """
        if not self.has_classifier:
            raise TypeError(f"{self.name}: classifier_calibration needs a classifier (class output).")
        if not self.classifier_fitted:
            raise RuntimeError(f"{self.name}: fit the classifier first.")
        if int(n_bins) < 1:
            raise ValueError("n_bins must be at least 1.")
        window = self.boundary_window if window is None else int(window)
        X = self._encode(values)
        n = X.shape[0]
        true = self._class_indices(labels, n, "calibration check")
        run_ids = self._run_ids(run_ids, n, "calibration check")
        probabilities = self._probabilities(X)
        confidence = probabilities.max(axis=1)
        correct = (np.argmax(probabilities, axis=1) == true).astype(float)
        result = {"n_bins": int(n_bins), "window": window,
                  "overall": self._expected_calibration_error(confidence, correct, int(n_bins)),
                  "near_boundary": None}
        if not _synthetic(run_ids):
            near = self._near_boundary_rows(true, run_ids, window)
            if near.any():
                result["near_boundary"] = self._expected_calibration_error(confidence[near], correct[near],
                                                                           int(n_bins))
        return result

    def test_classifier(self, values, labels, run_ids=None) -> dict:
        """
        Measure the classifier on test runs (never used for training or
        validation) and record the result in classifier_test.

        Returns
        -------
        dict with "accuracy", "balanced_accuracy" (mean recall over the
        classes present), "recall" per class, "confusion" (rows = true class,
        columns = predicted), "n_rows", "n_runs" and, with a gate, "passed".
        """
        if not self.classifier_fitted:
            raise RuntimeError(f"{self.name}: fit the classifier before testing it.")
        X = self._encode(values, "test values")
        n = X.shape[0]
        run_ids = self._run_ids(run_ids, n, "test")
        self._check_disjoint(run_ids, "test", ["training", "validation"])
        true = self._class_indices(labels, n, "test")
        result = self._classification_metrics(X, true)
        result["n_runs"] = int(np.unique(run_ids).size)
        result["calibration_check"] = self.classifier_calibration(values, labels, run_ids)
        if self.min_class_accuracy is not None:
            result["passed"] = bool(self._gate_value(result) >= self.min_class_accuracy)
        self.classifier_test = result
        self._record_test_runs(run_ids)
        return result

    def _classification_metrics(self, X, true) -> dict:
        k = self.class_output.num_classes
        predicted = np.argmax(self._probabilities(X), axis=1)
        confusion = np.bincount(true * k + predicted, minlength=k * k).reshape(k, k)
        counts = confusion.sum(axis=1)
        present = counts > 0
        recall = {self.class_output.categories[i]: float(confusion[i, i] / counts[i]) for i in np.flatnonzero(present)}
        predicted_counts = confusion.sum(axis=0)
        # precision of each class present in the test rows (0 if it was never predicted)
        precision = {self.class_output.categories[i]: float(confusion[i, i] / predicted_counts[i])
                     if predicted_counts[i] else 0.0 for i in np.flatnonzero(present)}
        return {
            "accuracy": float(np.trace(confusion) / max(1, true.size)),
            "balanced_accuracy": float(np.mean(list(recall.values()))) if recall else float("nan"),
            "recall": recall,
            "precision": precision,
            "confusion": confusion,
            "n_rows": int(true.size),
        }

    # ------------------------------------------------------------------
    # Fitting the regressors
    # ------------------------------------------------------------------

    # Methodology [NR-13] (discussed): which classes get regressors: rows with outputs, min_runs counted in runs,
    #   regress_classes, single_regressor_set. See docs/necessary_reading.md.
    def fit_regressors(self, values, Y, run_ids=None, labels=None, val_values=None, val_Y=None, val_labels=None,
                       val_run_ids=None, warm_start: Optional["EmulatorComponent"] = None) -> "EmulatorComponent":
        """
        Train one regressor per class that can be emulated (or one for all rows
        without a classifier), using the true class labels to pick each class's
        rows. run_ids=None: every row is its own run. warm_start: a previously
        fitted component whose neural-network regressor sets (matched by
        class, or the single set) give the starting weights.

        Raises
        ------
        RuntimeError
            With a class output: if the classifier is not fitted or, when
            min_class_accuracy is set, has not been tested or did not reach it.
        """
        if self.has_classifier:
            if not self.classifier_fitted:
                raise RuntimeError(f"{self.name}: fit the classifier before the regressors.")
            if self.min_class_accuracy is not None:
                if self.classifier_test is None:
                    raise RuntimeError(f"{self.name}: test the classifier (test_classifier) before training "
                                       f"regressors; min_class_accuracy={self.min_class_accuracy}.")
                if not self.classifier_passed:
                    raise RuntimeError(f"{self.name}: classifier {self.class_accuracy_metric} accuracy "
                                       f"{self._gate_value(self.classifier_test):.3f} "
                                       f"is below min_class_accuracy={self.min_class_accuracy}; regressors are "
                                       "not trained.")
        else:
            self._used_runs = {"training": set(), "validation": set()}
        self._reset_regressors()
        X = self._encode(values, "training values")
        n = X.shape[0]
        Y = self._targets(Y, n, "training")
        run_ids = self._run_ids(run_ids, n, "training")
        classes = self._class_indices(labels, n, "training")
        X_val, Y_val, classes_val, run_val = self._validation(val_values, val_Y, val_labels, val_run_ids, True)
        if run_val is not None:
            shared = set(np.unique(run_ids).tolist()) & set(np.unique(run_val).tolist())
            if shared:
                raise ValueError(f"{self.name}: {len(shared)} run(s) are in both the training and validation data "
                                 f"(e.g. {sorted(shared, key=str)[:3]}); every run must have one role.")
        if self.has_classifier:  # also keep clear of the classifier's runs in the other role
            self._check_disjoint(run_ids, "training", ["validation"])
            if run_val is not None:
                self._check_disjoint(run_val, "validation", ["training"])
        if self.test_runs_overlap(run_ids) or (run_val is not None and self.test_runs_overlap(run_val)):
            raise ValueError(f"{self.name}: some of these runs were used to test the classifier.")
        self._record_runs(run_ids, run_val)
        half = None if run_val is None else self._calibration_half(run_val)
        self._warm_start_source = warm_start

        if self.has_classifier:
            categories = self.class_output.categories
            names = self.outputs.regression_names
            excluded, eligible = [], []
            for i, c in enumerate(categories):
                rows = classes == i
                if self.regress_classes is not None and c not in self.regress_classes:
                    excluded.append(c)
                    continue
                if not rows.any():
                    continue  # a missing class (see missing_classes)
                lacking = [names[j] for j in range(Y.shape[1]) if not np.isfinite(Y[rows, j]).any()]
                if lacking:
                    self.classes_without_outputs[c] = lacking
                    if len(lacking) < len(names):
                        _warn(f"{self.name}: class {c!r} has values for some outputs but none for {lacking}; "
                              "it gets no regressor.")
                    continue
                n_runs = int(np.unique(run_ids[rows]).size)
                if n_runs < self.min_runs and not self.single_regressor_set:
                    self.skipped_classes[c] = n_runs
                    _warn(f"{self.name}: class {c!r} has {n_runs} run(s), fewer than min_runs={self.min_runs}; "
                          "it gets no regressor, and points in it get NaN outputs.")
                    continue
                if self.single_regressor_set:
                    eligible.append(int(i))
                    continue
                val_rows = None if X_val is None else classes_val == i
                self._current_set_key = int(i)
                self.regressor_sets[int(i)] = self._fit_set(
                    f"class {c!r}", X[rows], Y[rows], run_ids[rows], X_val, Y_val, run_val, val_rows, half,
                    self._seed(1 + int(i)))
                self.covered[int(i)] = int(i)
            self.excluded_classes = tuple(excluded)
            if self.single_regressor_set and eligible:
                pooled_runs = int(np.unique(run_ids[np.isin(classes, eligible)]).size)
                if pooled_runs < self.min_runs:
                    for i in eligible:
                        self.skipped_classes[categories[i]] = int(np.unique(run_ids[classes == i]).size)
                    _warn(f"{self.name}: the classes for the single regressor set have {pooled_runs} run(s) together, "
                          f"fewer than min_runs={self.min_runs}; no regressor is trained.")
                    eligible = []
            if self.single_regressor_set and eligible:
                rows = np.isin(classes, eligible)
                val_rows = None if X_val is None else np.isin(classes_val, eligible)
                self._current_set_key = None
                self.regressor_sets[None] = self._fit_set(
                    "the single regressor set", X[rows], Y[rows], run_ids[rows], X_val, Y_val, run_val, val_rows,
                    half, self._seed(1))
                self.covered = {i: None for i in eligible}
        else:
            keep = self._rows_with_outputs(Y)
            X, Y, run_ids = X[keep], Y[keep], run_ids[keep]
            if X_val is not None:
                keep_val = self._rows_with_outputs(Y_val)
                X_val, Y_val, run_val = X_val[keep_val], Y_val[keep_val], run_val[keep_val]
                half = self._calibration_half(run_val) if run_val.size else None
                if not keep_val.any():
                    X_val = Y_val = run_val = None
            n_runs = int(np.unique(run_ids).size)
            if n_runs < self.min_runs:
                _warn(f"{self.name}: only {n_runs} run(s), fewer than min_runs={self.min_runs}; training anyway "
                      "because there is no class output to fall back on.")
            val_rows = None if X_val is None else np.ones(X_val.shape[0], dtype=bool)
            self._current_set_key = None
            self.regressor_sets[None] = self._fit_set("all rows", X, Y, run_ids, X_val, Y_val, run_val, val_rows,
                                                      half, self._seed(1))
        self._warm_start_source = None
        self.regressors_fitted = True
        return self

    @property
    def warm_started(self) -> dict:
        """Which models started from a previous model's weights in the last fit."""
        out = {"classifier": bool(getattr(self.classifier, "warm_started", False))}
        for key, rset in self.regressor_sets.items():
            label = "all" if key is None else self.class_output.categories[key]
            out[label] = bool(getattr(rset.regressor, "warm_started", False))
        return out

    @staticmethod
    def _rows_with_outputs(Y) -> np.ndarray:
        """True for rows with at least one output value (all rows when there are no regression outputs)."""
        if Y.shape[1] == 0:
            return np.ones(Y.shape[0], dtype=bool)
        return np.isfinite(Y).any(axis=1)

    def test_runs_overlap(self, run_ids) -> bool:
        """True if any of these runs were used to test the classifier."""
        if _synthetic(np.asarray(run_ids, dtype=object).ravel()):
            return False
        return bool(self._test_runs & set(np.unique(run_ids).tolist()))

    def _fit_calibrations(self, mean, std, Z, what) -> dict:
        """One Calibration per coverage (or one "rms" calibration), keyed as described in RegressorSet."""
        keys = [None] if self.calibration == "rms" else list(self.coverages)
        calibrations = {}
        for key in keys:
            try:
                calibrations[key] = Calibration.fit(mean, std, Z, self.calibration,
                                                    ONE_SIGMA_COVERAGE if key is None else key)
            except ValueError as error:
                _warn(f"{self.name}, {what}: calibration skipped ({error}).")
                return {}
        return calibrations

    def _fit_set(self, what, X, Y, run_ids, X_val, Y_val, run_val, val_rows, half, seed) -> RegressorSet:
        n_runs = int(np.unique(run_ids).size)
        try:
            scalings = self.outputs.fit_scaling(Y)
        except ValueError as error:
            raise ValueError(f"{self.name}, {what}: {error}") from error
        Z = self.outputs.normalize(Y, scalings)
        has_val = val_rows is not None and val_rows.any()
        split = False
        if has_val:
            stop, calibrate, split = self._split_rows(val_rows, run_val, half)
            Z_val = self.outputs.normalize(Y_val, scalings)
        regressor = self.regressor_spec.build_regressor(seed)
        previous = getattr(self, "_warm_start_source", None)
        if previous is not None and hasattr(regressor, "warm_start_from"):
            key = self._current_set_key
            if key in previous.regressor_sets:
                regressor.warm_start_from(previous.regressor_sets[key].regressor)
        if has_val:
            regressor.fit(X, Z, X_val[stop], Z_val[stop], run_ids)
        else:
            regressor.fit(X, Z, groups=run_ids)

        calibrations = {}
        if not regressor.has_uncertainty:
            _warn(f"{self.name}, {what}: the '{self.regressor_spec.name}' regressor gives no uncertainty; "
                  "use an ensemble (n_members > 1, with bootstrap=True for deterministic algorithms).")
        elif not has_val:
            _warn(f"{self.name}, {what}: no validation runs, so the predicted uncertainty is not calibrated.")
        correlation = None
        if regressor.has_uncertainty and has_val:
            mean, variance = regressor.predict_moments(X_val[calibrate])
            calibrations = self._fit_calibrations(mean, np.sqrt(variance), Z_val[calibrate], what)
            correlation = OutputCorrelation.fit(Z_val[calibrate] - mean, np.sqrt(variance), run_val[calibrate])
        distance = TrainingDistance(X, quantile=self.distance_quantile)
        if has_val:
            distance.fit_reference(X_val[calibrate])
        return RegressorSet(regressor, scalings, calibrations, n_runs, int(X.shape[0]), split, correlation,
                            distance)

    # ------------------------------------------------------------------
    # Fitting everything
    # ------------------------------------------------------------------

    def fit(self, values, Y=None, run_ids=None, labels=None,
            val_values=None, val_Y=None, val_labels=None, val_run_ids=None,
            test_values=None, test_Y=None, test_labels=None, test_run_ids=None,
            warm_start: Optional["EmulatorComponent"] = None) -> "EmulatorComponent":
        """
        Train and test everything: the classifier, its test (and the gate),
        the regressors, and the final test report.

        Parameters
        ----------
        values, Y, run_ids, labels : training rows (see fit_regressors).
        val_values, val_Y, val_labels, val_run_ids : validation rows.
        test_values, test_Y, test_labels, test_run_ids : test rows, never
            used for training. Required when min_class_accuracy is set.

        Any run_ids left out (None) make every row of that role its own run.
        warm_start: a previously fitted component; its neural networks give
        the starting weights (see fit_classifier and fit_regressors).
        If the classifier misses min_class_accuracy, the regressors are not
        trained (status "classifier below threshold") and a warning is given.
        """
        has_test = test_values is not None
        if self.has_classifier and self.min_class_accuracy is not None and not has_test:
            raise ValueError(f"{self.name}: min_class_accuracy={self.min_class_accuracy} needs test runs "
                             "(test_values and test_labels).")
        if self.has_classifier:
            self.fit_classifier(values, run_ids, labels, val_values, val_labels, val_run_ids, warm_start)
            if has_test:
                self.test_classifier(test_values, test_labels, test_run_ids)
                if self.classifier_passed is False:
                    _warn(f"{self.name}: classifier accuracy {self.classifier_test['accuracy']:.3f} on the test "
                          f"runs is below min_class_accuracy={self.min_class_accuracy}; regressors not trained.")
                    return self
        self.fit_regressors(values, Y, run_ids, labels, val_values, val_Y, val_labels, val_run_ids, warm_start)
        if has_test:
            self.test(test_values, test_Y, test_labels, test_run_ids)
        else:
            _warn(f"{self.name}: no test runs, so no independent accuracy or error report (test_report is None).")
        return self

    def test(self, values, Y, labels=None, run_ids=None) -> dict:
        """
        Final report on test runs never used for training or validation,
        stored in test_report:

        * classifier metrics (see test_classifier);
        * "regression": per class, the metrics of evaluate with the primary
          calibration, and "regression_by_coverage": the same for every
          calibration;
        * with a classifier: "calibration_check" (classifier_calibration),
          "by_confidence" (error_by_confidence) and, when run IDs are given
          and there is one regressor set per class, "boundary_consistency"
          for the boundary_groups if set, else "boundaries"
          (boundary_crossings, summaries only);
        * "correlation_check" and "distance_check" (see _uncertainty_checks).
        """
        if not self.fitted:
            raise RuntimeError(f"{self.name} has not been fitted yet.")
        n = np.asarray(values, dtype=object).reshape(-1, len(self.inputs)).shape[0]
        run_ids = self._run_ids(run_ids, n, "test")
        self._check_disjoint(run_ids, "test", ["training", "validation"])
        report = self.evaluate(values, Y, labels)
        report["n_runs"] = int(np.unique(run_ids).size)
        report["regression_by_coverage"] = [[c, self.evaluate(values, Y, labels, coverage=c)["regression"]]
                                            for c in self._coverage_keys()]
        if self.has_classifier:
            self.classifier_test = {k: report[k] for k in ("accuracy", "balanced_accuracy", "recall", "confusion",
                                                             "n_rows")}
            self.classifier_test["n_runs"] = report["n_runs"]
            report["calibration_check"] = self.classifier_calibration(values, labels, run_ids)
            self.classifier_test["calibration_check"] = report["calibration_check"]
            if self.min_class_accuracy is not None:
                self.classifier_test["passed"] = bool(self._gate_value(report) >= self.min_class_accuracy)
            if len(self.outputs.regression_outputs):
                report["by_confidence"] = self.error_by_confidence(values, Y, labels)
                if not _synthetic(run_ids) and not self.single_regressor_set:
                    if self.boundary_groups is None:
                        report["boundaries"] = self.boundary_crossings(values, labels, run_ids, Y, details=False)
                    else:
                        report["boundary_consistency"] = self.boundary_consistency(
                            values, labels, run_ids, self.boundary_groups, Y)
        report["correlation_check"], report["distance_check"] = self._uncertainty_checks(values, Y, labels, run_ids)
        self._record_test_runs(run_ids)
        self.test_report = report
        return report

    def _uncertainty_checks(self, values, Y, labels, run_ids):
        """
        On test runs, per class with a regressor (rows truly in the class):
        compare_correlations against the calibration R, and the fraction of
        rows that are far from the training data ("far_fraction"; about
        1 - distance_quantile when test runs are spread like calibration runs).
        """
        X = self._encode(values)
        n = X.shape[0]
        Y = self._targets(Y, n, "test")
        true = self._class_indices(labels, n, "test")
        names = list(self.outputs.regression_names)
        correlation_check, distance_check = [], []
        for key, rset in self.regressor_sets.items():
            if true is None:
                rows = np.arange(n)
            else:
                rows = np.flatnonzero(np.isin(true, [i for i, k in self.covered.items() if k == key]))
            label = "all" if key is None else self.class_output.categories[key]
            if rows.size == 0:
                continue
            if rset.distance is not None and rset.distance.threshold is not None:
                d = rset.distance.distance(X[rows])
                distance_check.append({"class": label, "n_rows": int(rows.size),
                                       "far_fraction": float(np.mean(d > rset.distance.threshold)),
                                       "median_ratio": float(np.median(d) / rset.distance.median)
                                       if rset.distance.median else float("nan")})
            if rset.correlation is not None and len(names) >= 2:
                mean_t, std_t = self._transformed(key, X[rows], calibrated=False)
                errors = self._truth_transformed(Y[rows]) - mean_t
                check = compare_correlations(rset.correlation, errors, std_t, run_ids[rows], names)
                check["class"] = label
                correlation_check.append(check)
        return correlation_check, distance_check

    def _coverage_keys(self) -> list:
        """The calibration keys in use (coverages, or [None] for "rms")."""
        return [None] if self.calibration == "rms" else list(self.coverages)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _require_fitted(self):
        if not self.fitted:
            raise RuntimeError(f"{self.name} has not been fitted yet (status: {self.status}).")

    def _probabilities(self, X):
        p = self.classifier.predict_proba(X)
        return p if self.class_calibration is None else self.class_calibration.apply(p)

    def _pick_calibration(self, rset: RegressorSet, coverage):
        """The calibration of rset for coverage (None = the primary one); None if uncalibrated."""
        if not rset.calibrations:
            return None
        if coverage is None:
            return rset.calibration
        for key, calibration in rset.calibrations.items():
            if key is not None and np.isclose(key, coverage, rtol=0, atol=1e-9):
                return calibration
        raise ValueError(f"{self.name}: no calibration for coverage {coverage}; available: "
                         f"{[k for k in rset.calibrations]}.")

    def _check_coverage(self, coverage):
        if coverage is None:
            return
        if self.calibration == "rms":
            raise ValueError(f"{self.name}: the 'rms' calibration has no coverages; leave coverage=None.")
        if not any(np.isclose(c, coverage, rtol=0, atol=1e-9) for c in self.coverages):
            raise ValueError(f"{self.name}: no calibration for coverage {coverage}; available: {list(self.coverages)}.")

    def _given_classes(self, classes, n):
        """Class indices from a label (or one label per row) given to predict; must have regressors."""
        if not self.has_classifier:
            raise TypeError(f"{self.name}: there is no classifier, so classes cannot be given.")
        labels = np.asarray(classes, dtype=object)
        if labels.ndim == 0:
            labels = np.full(n, labels.item(), dtype=object)
        labels = labels.ravel()
        if labels.shape != (n,):
            raise ValueError(f"{self.name}: give one class, or one class per point ({n}).")
        index = np.asarray(self.class_output.to_index(labels), dtype=int)
        without = sorted({self.class_output.categories[i] for i in np.unique(index) if i not in self.covered},
                         key=str)
        if without:
            raise ValueError(f"{self.name}: no regressor for class(es) {without}; classes with regressors are "
                             f"{list(self.fitted_classes)}.")
        return index

    def _groups(self, classes, n):
        """(regressor-set key, row indices) for each regressor set that has rows to predict."""
        if classes is None:
            return [(None, np.arange(n))] if None in self.regressor_sets else []
        groups = []
        for key in self.regressor_sets:
            served = [i for i, k in self.covered.items() if k == key]
            rows = np.flatnonzero(np.isin(classes, served))
            if rows.size:
                groups.append((key, rows))
        return groups

    def _transformed(self, key, X, coverage=None, calibrated=True):
        """
        Mean and std of regressor `key` at encoded inputs X, both in the
        transformed space (physical units, or dex for log-space outputs).
        """
        rset = self.regressor_sets[key]
        z_mean, z_var = rset.regressor.predict_moments(X)
        z_std = np.sqrt(z_var)
        calibration = self._pick_calibration(rset, coverage) if calibrated else None
        if calibration is not None:
            z_std = calibration.apply(z_std)
        mean_t = z_mean * [s.scale for s in rset.scalings] + [s.offset for s in rset.scalings]
        return mean_t, self.outputs.denormalize_std(z_std, rset.scalings)

    def _truth_transformed(self, Y):
        """Physical targets to the transformed space, column by column (NaN stays NaN)."""
        return np.column_stack([o.transform(Y[:, j]) for j, o in enumerate(self.outputs.regression_outputs)])

    def predict(self, values, return_std: bool = True, calibrated: bool = True, coverage: Optional[float] = None,
                classes=None, class_uncertainty: bool = False, expert_disagreement: bool = False,
                return_covariance: bool = False, distance: bool = True,
                n_samples: int = 100, rng=None, warn: bool = True) -> ComponentPrediction:
        """
        Predict the class and the regression outputs of each point.

        Parameters
        ----------
        values : (n, n_inputs) array, or one point
        return_std : bool, optional
            Also return the epistemic std. Default True.
        calibrated : bool, optional
            Apply the validation calibration to the std and the class
            probabilities (where fitted). Default True.
        coverage : float, optional
            Which calibration to apply, e.g. 0.95 for inference. Default: the
            first of ``coverages`` (0.683).
        classes : label or (n,) labels, optional
            Use this class's regressor instead of the classifier's choice
            (each class must have a regressor). The classifier still runs, and
            classifier_agrees shows where it would have chosen the same.
        class_uncertainty : bool, optional
            Also return the classifier's entropy and mutual information
            (uses n_samples dropout passes for neural networks).
        expert_disagreement : bool, optional
            Also return between_expert_variance. For each point and output,

                V = sum_k w_k (mu_k - mu_bar)^2,  mu_bar = sum_k w_k mu_k,

            where k runs over the classes that have a regressor and a
            calibrated probability p_k >= 1e-6 at the point; w_k = p_k / sum_j
            p_j over those classes (weights summing to 1); mu_k is class k's
            regressor mean at the point in the transformed space; and mu_bar
            is their weighted mean. V is the between-expert term of the
            mixture-of-experts variance: 0 where only one expert is probable,
            large near a boundary where the experts disagree; NaN where no
            expert is probable. Costs one extra regressor evaluation per
            probable class.
        return_covariance : bool, optional
            Also return covariance, the emulator covariance D R D of each
            point (needs return_std).
        distance : bool, optional
            Also return distance_to_training, distance_ratio and
            near_training (one nearest-neighbour search per point). Default
            True.
        warn : bool, optional
            Warn when points lie outside the input bounds. Default True; the
            flags in the result are set either way.
        """
        self._require_fitted()
        if calibrated:
            self._check_coverage(coverage)
        X = self._encode(values)
        n, n_out = X.shape[0], len(self.outputs.regression_outputs)
        inside = self._check_bounds(values, warn)
        mean = np.full((n, n_out), np.nan)
        std = np.full((n, n_out), np.nan) if return_std else None
        result = ComponentPrediction(mean, std, np.zeros(n, dtype=bool), inside)
        if calibrated and self.calibration != "rms":
            result.coverage = self.coverages[0] if coverage is None else float(coverage)

        route = None
        probabilities = None
        if self.has_classifier:
            adjust = self.class_calibration if calibrated else None
            if class_uncertainty:
                samples = self.classifier.predict_proba_samples(X, n_samples, rng)
                if samples is not None:
                    samples = samples if adjust is None else adjust.apply(samples)
                    probabilities = samples.mean(axis=0)
                    result.mutual_information = mutual_information(samples)
                else:
                    probabilities = self.classifier.predict_proba(X)
                    probabilities = probabilities if adjust is None else adjust.apply(probabilities)
                result.entropy = predictive_entropy(probabilities)
            else:
                probabilities = self.classifier.predict_proba(X)
                probabilities = probabilities if adjust is None else adjust.apply(probabilities)
            chosen = np.argmax(probabilities, axis=1)
            result.probabilities = probabilities
            if classes is None:
                route = chosen
            else:
                route = self._given_classes(classes, n)
                result.classifier_agrees = chosen == route
            result.class_index = route
            result.class_label = np.asarray(self.class_output.from_index(route), dtype=object).reshape(n)
        elif classes is not None:
            self._given_classes(classes, n)  # raises

        if return_covariance:
            if not return_std:
                raise ValueError(f"{self.name}: return_covariance needs return_std=True.")
            result.covariance = np.full((n, n_out, n_out), np.nan)
            result.correlated = np.zeros(n, dtype=bool)
        if distance:
            result.distance_to_training = np.full(n, np.nan)
            result.distance_ratio = np.full(n, np.nan)
            result.near_training = np.zeros(n, dtype=bool)
        for key, rows in self._groups(route, n):
            rset = self.regressor_sets[key]
            z_mean, z_var = rset.regressor.predict_moments(X[rows])
            mean[rows] = self.outputs.denormalize(z_mean, rset.scalings)
            if return_std:
                z_std = np.sqrt(z_var)
                calibration = self._pick_calibration(rset, coverage) if calibrated else None
                if calibration is not None:
                    z_std = calibration.apply(z_std)
                std[rows] = self.outputs.denormalize_std(z_std, rset.scalings)
                if return_covariance:
                    correlation = rset.correlation
                    matrix = np.eye(n_out) if correlation is None else correlation.matrix
                    result.covariance[rows] = std[rows][:, :, None] * matrix * std[rows][:, None, :]
                    result.correlated[rows] = correlation is not None
            if distance and rset.distance is not None:
                d = rset.distance.distance(X[rows])
                result.distance_to_training[rows] = d
                if rset.distance.median:
                    result.distance_ratio[rows] = d / rset.distance.median
                if rset.distance.threshold is not None:
                    result.near_training[rows] = d <= rset.distance.threshold
            result.has_regressor[rows] = True

        if expert_disagreement:
            result.between_expert_variance = self._between_expert_variance(X, probabilities)

        limits = np.zeros((n, n_out), dtype=bool)
        for j, o in enumerate(self.outputs.regression_outputs):
            limits[:, j] = np.asarray(o.within_limits(mean[:, j]), dtype=bool)
        result.outputs_within_limits = limits
        return result

    # Methodology [NR-09] (discussed): between-expert variance: the disagreement term of the mixture variance near
    #   boundaries. See docs/necessary_reading.md.
    def _between_expert_variance(self, X, probabilities):
        """See predict(expert_disagreement=True)."""
        n, n_out = X.shape[0], len(self.outputs.regression_outputs)
        if not self.has_classifier:
            return np.zeros((n, n_out))  # a single expert never disagrees with itself
        if self.single_regressor_set:   # every covered class uses the same expert
            probable = (probabilities[:, sorted(self.covered)] >= MIN_EXPERT_PROBABILITY).any(axis=1) \
                if self.covered else np.zeros(n, dtype=bool)
            return np.where(probable[:, None], 0.0, np.nan) * np.ones((n, n_out))
        keys = sorted(self.covered)
        weights = np.zeros((n, len(keys)))
        means = np.full((len(keys), n, n_out), np.nan)
        for j, key in enumerate(keys):
            rows = np.flatnonzero(probabilities[:, key] >= MIN_EXPERT_PROBABILITY)
            if rows.size:
                weights[rows, j] = probabilities[rows, key]
                means[j, rows], _ = self._transformed(self.covered[key], X[rows], calibrated=False)
        total = weights.sum(axis=1)
        out = np.full((n, n_out), np.nan)
        ok = total > 0
        w = weights[ok] / total[ok, None]                       # (m, K)
        mu = np.nan_to_num(means[:, ok])                        # (K, m, n_out); unused entries have w = 0
        mu_bar = np.einsum("mk,kmo->mo", w, mu)
        out[ok] = np.einsum("mk,kmo->mo", w, (mu - mu_bar[None]) ** 2)
        return out

    def kept_classes(self, probabilities, cutoff: float = MIN_EXPERT_PROBABILITY) -> np.ndarray:
        """
        The classes kept by the cumulative cutoff: for each point, the most
        probable classes, in decreasing probability, until the probability of
        the classes not yet kept falls to ``cutoff`` or below. A class is kept
        when the probability of the more probable classes is below 1 -
        cutoff, so the most probable class is always kept and the classes
        left out have total probability at most ``cutoff``. Returns a bool
        array of probabilities' shape (n, n_classes).
        """
        p = np.asarray(probabilities, dtype=float)
        order = np.argsort(-p, axis=1, kind="stable")
        sorted_p = np.take_along_axis(p, order, axis=1)
        before = np.cumsum(sorted_p, axis=1) - sorted_p            # mass of the more probable classes
        keep_sorted = (before < 1.0 - cutoff) & (sorted_p > 0)
        keep_sorted[:, 0] = True
        kept = np.zeros_like(keep_sorted)
        np.put_along_axis(kept, order, keep_sorted, axis=1)
        return kept

    # Methodology [NR-01] (discussed): building blocks of the class-marginalised likelihood with emulator error
    #   Sigma_obs + D R D (final inference; hard routing in active learning). See docs/necessary_reading.md.
    def class_predictions(self, values, accepted=None, cutoff: float = MIN_EXPERT_PROBABILITY,
                          coverage: Optional[float] = None, covariance: bool = True, n_samples: int = 0,
                          rng=0, warn: bool = True) -> dict:
        """
        The building blocks of a class-marginalised likelihood, for each point
        and each class kept by the cumulative cutoff (see kept_classes),
        restricted to the ``accepted`` classes if given:

            L(theta) = sum over kept accepted k of  p_k(theta) * L_k(theta),

        where p_k is the calibrated class probability and L_k the likelihood
        of the observations under class k's regressor, built by the caller
        from that class's mean and covariance (plus the observational
        covariance). All values are in the transformed space (physical units,
        or log10 for log-space outputs, so stds there are in dex).

        Returns a dict with
            "classes": the class labels (("all",) without a classifier),
            "probabilities" (n, C): calibrated class probabilities (ones
                without a classifier),
            "kept" (n, C): kept by the cutoff, accepted, and with a regressor,
            "mean", "std" (n, C, K): each kept class's regressor mean and
                calibrated std (NaN where not kept),
            "covariance" (n, C, K, K) or None: D R D with the class's error
                correlation R (identity where none was fitted),
            "samples" (S, n, C, K) or None: with n_samples > 0, coherent
                samples (each a fixed realisation of the emulator, e.g. one
                ensemble member) of each kept class's outputs; S can be fewer
                than n_samples for algorithms with a fixed number of samples.
        """
        self._require_fitted()
        self._check_coverage(coverage)
        X = self._encode(values)
        n, n_out = X.shape[0], len(self.outputs.regression_outputs)
        self._check_bounds(values, warn)
        if self.has_classifier:
            classes = tuple(self.class_output.categories)
            probabilities = self._probabilities(X)
            kept = self.kept_classes(probabilities, cutoff)
            if accepted is not None:
                allowed = np.zeros(len(classes), dtype=bool)
                allowed[np.asarray(self.class_output.to_index(np.asarray(list(accepted), dtype=object)), int)] = True
                kept &= allowed
            kept &= np.isin(np.arange(len(classes)), list(self.covered))[None, :]
            served = {i: self.covered[i] for i in self.covered}
        else:
            classes = ("all",)
            probabilities = np.ones((n, 1))
            kept = np.full((n, 1), None in self.regressor_sets)
            served = {0: None} if None in self.regressor_sets else {}
        C = len(classes)
        mean = np.full((n, C, n_out), np.nan)
        std = np.full((n, C, n_out), np.nan)
        cov = np.full((n, C, n_out, n_out), np.nan) if covariance else None
        samples_out = None
        for k, key in served.items():
            rows = np.flatnonzero(kept[:, k])
            if rows.size == 0:
                continue
            m, sd = self._transformed(key, X[rows], coverage)
            mean[rows, k], std[rows, k] = m, sd
            if covariance:
                correlation = self.regressor_sets[key].correlation
                matrix = np.eye(n_out) if correlation is None else correlation.matrix
                cov[rows, k] = sd[:, :, None] * matrix * sd[:, None, :]
            if n_samples > 0:
                rset = self.regressor_sets[key]
                z = rset.regressor.predict_samples(X[rows], n_samples, rng)
                calibration = self._pick_calibration(rset, coverage)
                if calibration is not None:
                    centre = rset.regressor.predict(X[rows])
                    z = centre + (z - centre) * calibration.factors
                t = z * [sc.scale for sc in rset.scalings] + [sc.offset for sc in rset.scalings]
                if samples_out is None:
                    samples_out = np.full((t.shape[0], n, C, n_out), np.nan)
                m_s = min(t.shape[0], samples_out.shape[0])
                samples_out[:m_s, rows, k] = t[:m_s]
        return {"classes": classes, "probabilities": probabilities, "kept": kept, "mean": mean, "std": std,
                "covariance": cov, "samples": samples_out}

    def predict_samples(self, values, n_samples: int = 100, calibrated: bool = True,
                        coverage: Optional[float] = None, classes=None, rng=None, warn: bool = True) -> np.ndarray:
        """
        Samples of the regression outputs in physical units, shape
        (n_samples, n, n_outputs), each row from the regressor of its class
        (the classifier's choice, or ``classes``); NaN where there is none.
        With calibration (the one chosen by ``coverage``, default the first),
        each sample's deviation from the mean is scaled by the calibration
        factor.

        Algorithms with a fixed number of natural samples (e.g. a 5-member
        neural-network ensemble without dropout) return that many, so the
        first axis can be shorter than n_samples.
        """
        self._require_fitted()
        if calibrated:
            self._check_coverage(coverage)
        X = self._encode(values)
        n, n_out = X.shape[0], len(self.outputs.regression_outputs)
        self._check_bounds(values, warn)
        if classes is not None:
            route = self._given_classes(classes, n)
        elif self.has_classifier:
            route = np.argmax(self._probabilities(X), axis=1)
        else:
            route = None
        out = np.full((n_samples, n, n_out), np.nan)
        filled = 0
        for key, rows in self._groups(route, n):
            rset = self.regressor_sets[key]
            z = rset.regressor.predict_samples(X[rows], n_samples, rng)
            calibration = self._pick_calibration(rset, coverage) if calibrated else None
            if calibration is not None:
                centre = rset.regressor.predict(X[rows])
                z = centre + (z - centre) * calibration.factors
            m = z.shape[0]
            out[:m, rows] = self.outputs.denormalize(z.reshape(-1, n_out), rset.scalings).reshape(m, rows.size, n_out)
            filled = max(filled, m)
        return out[:filled] if filled else out

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _error_metrics(error, std) -> dict:
        """
        Metrics for one output from errors e = truth - prediction and predicted
        stds s (transformed space), over the finite entries.
        """
        ok = np.isfinite(error)
        e, s = error[ok], std[ok]
        with np.errstate(invalid="ignore", divide="ignore"):
            z = e / s
        finite = np.isfinite(z)
        z = z[finite]
        return {
            "n": int(ok.sum()),
            "rmse": float(np.sqrt(np.mean(e * e))) if e.size else float("nan"),
            "mean_std": float(np.mean(s)) if s.size else float("nan"),
            "z_rms": float(np.sqrt(np.mean(z ** 2))) if z.size else float("nan"),
            "coverage_1sigma": float(np.mean(np.abs(z) <= 1)) if z.size else float("nan"),
            "coverage_95": float(np.mean(np.abs(z) <= _Z95)) if z.size else float("nan"),
        }

    def evaluate(self, values, Y=None, labels=None, calibrated: bool = True,
                 coverage: Optional[float] = None) -> dict:
        """
        Error metrics on any data with known answers. For the final,
        independent numbers use test(), which also checks the runs were never
        used for training.

        Classification: "accuracy", "balanced_accuracy", "recall" per class
        and "confusion" (rows = true class, columns = predicted). Regression,
        under "regression", for each class with a regressor, on the rows truly
        in that class (so it measures the regressor alone, not misrouting),
        per output in the transformed space, with e_i = y_i - mu_i the error of
        row i, s_i its predicted std (calibration chosen by ``coverage``) and
        z_i = e_i / s_i:

        * "n": rows with a known target,
        * "rmse": sqrt(mean of e_i^2),
        * "mean_std": mean of s_i,
        * "z_rms": sqrt(mean of z_i^2),
        * "coverage_1sigma": fraction with |z_i| <= 1 (0.683 when s_i is right
          for typical errors),
        * "coverage_95": fraction with |z_i| <= 1.96 (0.95 when s_i is right
          for the larger errors).
        """
        self._require_fitted()
        if calibrated:
            self._check_coverage(coverage)
        X = self._encode(values)
        n = X.shape[0]
        Y = self._targets(Y, n, "evaluation")
        result = {}
        if self.has_classifier:
            true = self._class_indices(labels, n, "evaluation")
            result.update(self._classification_metrics(X, true))
            groups = [(self.class_output.categories[i], self.covered[i], np.flatnonzero(true == i))
                      for i in sorted(self.covered)]
        else:
            groups = [("all", None, np.arange(n))]

        regression = {}
        for label, key, rows in groups:
            if rows.size == 0 or Y.shape[1] == 0:
                continue
            mean_t, std_t = self._transformed(key, X[rows], coverage, calibrated)
            error = self._truth_transformed(Y[rows]) - mean_t
            metrics = {name: self._error_metrics(error[:, j], std_t[:, j])
                       for j, name in enumerate(self.outputs.regression_names)}
            regression[label] = metrics
        result["regression"] = regression
        return result

    # ------------------------------------------------------------------
    # Boundary diagnostics
    # ------------------------------------------------------------------

    def _ordered_runs(self, run_ids):
        """Row indices grouped by run, keeping the given row order within each run."""
        _, inverse = np.unique(np.asarray(run_ids, dtype=object).astype(str), return_inverse=True)
        return np.argsort(inverse, kind="stable"), inverse

    # Methodology [NR-09] (discussed): boundary diagnostics: crossings between classes along each run. See
    #   docs/necessary_reading.md.
    def boundary_crossings(self, values, labels, run_ids, Y=None, coverage: Optional[float] = None,
                           details: bool = True, pairs=None) -> dict:
        """
        Compare the experts of neighbouring classes where runs cross a class
        boundary.

        Within each run, rows are taken in the order given (so give each
        run's rows in track order). A crossing is a pair of consecutive rows
        a, b of one run whose true classes i and j differ. The boundary lies
        between them; its midpoint is taken halfway between the two rows in
        the encoded input space (so halfway in each parameter's own spacing,
        log or linear).

        For a crossing between two classes that both have regressors, at the
        midpoint,

            jump = mu_i - mu_j,   jump_z = |mu_i - mu_j| / sqrt(s_i^2 + s_j^2),

        where mu_i, mu_j are the two experts' means and s_i, s_j their
        calibrated stds (calibration chosen by ``coverage``), all in the
        transformed space. jump_z near or below 1 means the experts agree
        within their uncertainties; a large jump_z is a step in the emulator
        that its uncertainty does not cover. (If the simulator's outputs are
        themselves discontinuous at this boundary, a large jump is expected.)

        With Y (the simulator's values at the rows), each expert is also
        scored at both rows of the crossing, where the truth is known, by
        z = (y - mu) / s: "own" for the expert of the row's true class,
        "cross" for the other expert, extrapolating past its boundary.

        pairs : iterable of (label, label), optional
            Only compare the experts for these pairs of classes (counts are
            still given for every pair). Default: every pair.

        Returns
        -------
        dict with
            "n_crossings": all crossings found,
            "without_regressor": crossings where either class has no regressor,
            "crossing_counts": every pair of classes that runs cross between,
                with "classes", "n_crossings" and "both_have_regressors",
            "pairs": one entry per compared pair (both with regressors), with
                "classes" [i, j] (labels), "n_crossings", and per output
                "jump_z" and "abs_jump" summaries (median, p90, max) and,
                with Y, "own_abs_z" and "cross_abs_z" summaries. With
                details=True each entry also has "crossings": per-crossing
                arrays run_ids, rows (indices a, b into the given rows),
                jump and jump_z (n_crossings, n_outputs).
        """
        if not self.has_classifier:
            raise TypeError(f"{self.name}: boundary crossings need a classifier (class output).")
        if self.single_regressor_set:
            raise TypeError(f"{self.name}: with a single regressor set every class has the same expert, so experts "
                            "cannot disagree at a boundary; use evaluate or error_by_confidence instead.")
        self._require_fitted()
        if self.regressor_sets:
            self._check_coverage(coverage)
        X = self._encode(values)
        n = X.shape[0]
        classes = self._class_indices(labels, n, "boundary")
        run_ids = self._run_ids(run_ids, n, "boundary")
        Y = None if Y is None else self._targets(Y, n, "boundary")

        order, inverse = self._ordered_runs(run_ids)
        a, b = order[:-1], order[1:]
        same_run = inverse[a] == inverse[b]
        crossing = same_run & (classes[a] != classes[b])
        a, b = a[crossing], b[crossing]
        result = {"n_crossings": int(a.size), "without_regressor": 0, "crossing_counts": [], "pairs": []}
        if a.size == 0:
            return result
        lo = np.minimum(classes[a], classes[b])
        hi = np.maximum(classes[a], classes[b])
        has_both = np.array([(i in self.covered) and (j in self.covered) for i, j in zip(lo, hi)])
        result["without_regressor"] = int((~has_both).sum())
        names = self.outputs.regression_names
        categories = self.class_output.categories
        truth = None if Y is None else self._truth_transformed(Y)
        for i, j in sorted({(int(x), int(y)) for x, y in zip(lo, hi)}):
            sel = (lo == i) & (hi == j)
            result["crossing_counts"].append({"classes": [categories[i], categories[j]],
                                              "n_crossings": int(sel.sum()),
                                              "both_have_regressors": bool(has_both[sel][0])})
        wanted = None if pairs is None else self._index_pairs(pairs)

        for i, j in sorted({(int(x), int(y)) for x, y, ok in zip(lo, hi, has_both) if ok}):
            if wanted is not None and (i, j) not in wanted:
                continue
            sel = np.flatnonzero(has_both & (lo == i) & (hi == j))
            ra, rb = a[sel], b[sel]
            midpoint = 0.5 * (X[ra] + X[rb])
            mu_i, s_i = self._transformed(i, midpoint, coverage)
            mu_j, s_j = self._transformed(j, midpoint, coverage)
            jump = mu_i - mu_j
            jump_z = np.abs(jump) / np.sqrt(s_i ** 2 + s_j ** 2)
            entry = {"classes": [categories[i], categories[j]], "n_crossings": int(sel.size),
                     "outputs": {}}
            for k, name in enumerate(names):
                entry["outputs"][name] = {"jump_z": _summary_stats(jump_z[:, k]),
                                          "abs_jump": _summary_stats(np.abs(jump[:, k]))}
            if truth is not None:
                rows = np.concatenate([ra, rb])
                own_class = classes[rows]
                other = np.where(own_class == i, j, i)
                own_z = np.full((rows.size, len(names)), np.nan)
                cross_z = np.full_like(own_z, np.nan)
                for key in (i, j):
                    use = own_class == key
                    if use.any():
                        m, s = self._transformed(key, X[rows[use]], coverage)
                        own_z[use] = (truth[rows[use]] - m) / s
                    use = other == key
                    if use.any():
                        m, s = self._transformed(key, X[rows[use]], coverage)
                        cross_z[use] = (truth[rows[use]] - m) / s
                for k, name in enumerate(names):
                    entry["outputs"][name]["own_abs_z"] = _summary_stats(np.abs(own_z[:, k]))
                    entry["outputs"][name]["cross_abs_z"] = _summary_stats(np.abs(cross_z[:, k]))
            if details:
                entry["crossings"] = {"run_ids": run_ids[ra], "rows": np.column_stack([ra, rb]),
                                      "jump": jump, "jump_z": jump_z}
            result["pairs"].append(entry)
        return result

    def _index_pairs(self, pairs) -> set:
        """Pairs of class labels to a set of (i, j) category positions with i < j."""
        out = set()
        for pair in pairs:
            pair = list(pair)
            if len(pair) != 2:
                raise ValueError(f"{self.name}: each pair needs exactly two classes (got {pair}).")
            i, j = (int(k) for k in np.asarray(self.class_output.to_index(np.array(pair, dtype=object))).ravel())
            if i == j:
                raise ValueError(f"{self.name}: a pair needs two different classes (got {pair}).")
            out.add((min(i, j), max(i, j)))
        return out

    def _group_pairs(self, groups) -> set:
        """
        Class groupings to the pairs to check: every pair of classes within a
        group, as (i, j) category positions with i < j.
        """
        if groups is None or isinstance(groups, (str, bytes)) or not len(groups):
            raise ValueError(f"{self.name}: give one or more groups of classes, e.g. [['MS', 'SGB', 'RGB']].")
        pairs = set()
        for group in groups:
            if isinstance(group, (str, bytes)):
                raise TypeError(f"{self.name}: each group must be a sequence of class labels (got {group!r}).")
            members = list(dict.fromkeys(group))  # in order, duplicates removed
            if len(members) < 2:
                raise ValueError(f"{self.name}: each group needs at least two classes (got {list(group)}).")
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    pairs |= self._index_pairs([(members[x], members[y])])
        return pairs

    # Methodology [NR-09] (discussed): consistency of the experts across physically continuous boundaries, user
    #   groups, jump z > 2 in at most 10%. See docs/necessary_reading.md.
    def boundary_consistency(self, values, labels, run_ids, groups, Y=None, coverage: Optional[float] = None,
                             z_threshold: float = 2.0, max_fraction: float = 0.10, details: bool = False) -> dict:
        """
        Check that the experts agree where runs cross between classes that
        are physically continuous.

        Only the pairs within ``groups`` are checked, so classes that are
        physically disjoint (whose outputs genuinely jump between them, or
        that never meet) are not. Each group is a sequence of classes that
        join continuously, e.g. groups=[["MS", "SGB", "RGB"], ["HB", "AGB"]]
        checks MS|SGB, MS|RGB, SGB|RGB and HB|AGB wherever runs cross between
        them.

        At the midpoint of each crossing between classes i and j (see
        boundary_crossings),

            jump_z = |mu_i - mu_j| / sqrt(s_i^2 + s_j^2),

        where mu_i, mu_j are the two experts' means and s_i, s_j their
        calibrated stds (``coverage`` chooses the calibration), per output in
        the transformed space. If the output is continuous across the boundary
        and both experts' errors there are unbiased and Gaussian with those
        stds, jump_z is distributed as |N(0, 1)|, so a fraction
        2 * (1 - Phi(z_threshold)) of crossings exceed z_threshold (4.6% for
        the default 2.0), Phi being the standard normal cumulative
        distribution. An output is consistent across a pair when the fraction
        of its crossings with jump_z > z_threshold is at most max_fraction
        (default 0.10, allowing for sampling noise).

        Returns
        -------
        dict with
            "groups": the groups checked (labels),
            "z_threshold", "max_fraction",
            "consistent": True if every checked pair is consistent for every
                output; False if any is not; None if nothing could be checked,
            "checked": per checked pair, "classes", "n_crossings",
                "consistent", and per output "consistent", "fraction_above"
                and the summaries of boundary_crossings (with Y, also own and
                cross errors); with details=True also "crossings",
            "without_regressor": declared pairs that runs cross but where a
                class has no regressor ("missing": those classes),
            "no_crossings": declared pairs no run crosses between,
            "not_checked": pairs that runs cross but that no group declares
                (counted only).
        """
        if not self.has_classifier:
            raise TypeError(f"{self.name}: boundary consistency needs a classifier (class output).")
        if not z_threshold > 0:
            raise ValueError(f"z_threshold must be positive (got {z_threshold}).")
        if not 0 <= max_fraction <= 1:
            raise ValueError(f"max_fraction must be between 0 and 1 (got {max_fraction}).")
        declared = self._group_pairs(groups)
        categories = self.class_output.categories
        crossings = self.boundary_crossings(values, labels, run_ids, Y, coverage, details=True,
                                            pairs=[(categories[i], categories[j]) for i, j in declared])
        counts = {tuple(int(k) for k in self.class_output.to_index(np.array(c["classes"], dtype=object))): c
                  for c in crossings["crossing_counts"]}
        compared = {tuple(int(k) for k in self.class_output.to_index(np.array(e["classes"], dtype=object))): e
                    for e in crossings["pairs"]}
        names = self.outputs.regression_names
        result = {"groups": [list(dict.fromkeys(group)) for group in groups],
                  "z_threshold": float(z_threshold), "max_fraction": float(max_fraction),
                  "consistent": None, "checked": [], "without_regressor": [], "no_crossings": [], "not_checked": []}
        for i, j in sorted(declared):
            classes = [categories[i], categories[j]]
            if (i, j) not in counts:
                result["no_crossings"].append({"classes": classes})
            elif (i, j) not in compared:
                missing = [categories[k] for k in (i, j) if k not in self.covered]
                result["without_regressor"].append({"classes": classes, "n_crossings": counts[(i, j)]["n_crossings"],
                                                    "missing": missing})
            else:
                entry = compared[(i, j)]
                jump_z = entry["crossings"]["jump_z"]
                outputs = {}
                for k, name in enumerate(names):
                    finite = np.isfinite(jump_z[:, k])
                    above = float(np.mean(jump_z[finite, k] > z_threshold)) if finite.any() else float("nan")
                    outputs[name] = dict(entry["outputs"][name], fraction_above=above,
                                         consistent=bool(above <= max_fraction) if np.isfinite(above) else None)
                verdicts = [o["consistent"] for o in outputs.values() if o["consistent"] is not None]
                checked = {"classes": classes, "n_crossings": entry["n_crossings"],
                           "consistent": all(verdicts) if verdicts else None, "outputs": outputs}
                if details:
                    checked["crossings"] = entry["crossings"]
                result["checked"].append(checked)
        for (i, j), count in sorted(counts.items()):
            if (i, j) not in declared:
                result["not_checked"].append({"classes": count["classes"], "n_crossings": count["n_crossings"]})
        verdicts = [c["consistent"] for c in result["checked"] if c["consistent"] is not None]
        result["consistent"] = all(verdicts) if verdicts else None
        return result

    # Methodology [NR-09] (discussed): regression error binned by classifier confidence. See
    #   docs/necessary_reading.md.
    def error_by_confidence(self, values, Y, labels, bins: Sequence[float] = DEFAULT_CONFIDENCE_BINS,
                            coverage: Optional[float] = None) -> dict:
        """
        End-to-end regression error binned by the classifier's confidence.

        Each point is predicted as in predict (its most probable class picks
        the regressor), so the error includes misrouting. The confidence of a
        point is c = max_k p_k, its largest calibrated class probability;
        points with c in (lo, hi] fall in bin [lo, hi] (the first bin also
        takes c = lo). Low-confidence bins are the points near class
        boundaries.

        Returns
        -------
        dict with "bins": one entry per bin with "range" [lo, hi], "n_rows",
        "accuracy" (fraction routed to their true class), "predicted"
        (fraction routed to a class with a regressor), and per output the
        metrics of evaluate (n, rmse, mean_std, z_rms, coverage_1sigma,
        coverage_95) over the routed points whose truth is known.
        """
        if not self.has_classifier:
            raise TypeError(f"{self.name}: error_by_confidence needs a classifier (class output).")
        self._require_fitted()
        if self.regressor_sets:
            self._check_coverage(coverage)
        edges = np.asarray(bins, dtype=float)
        if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
            raise ValueError("bins must be increasing bin edges (at least two).")
        X = self._encode(values)
        n = X.shape[0]
        Y = self._targets(Y, n, "evaluation")
        true = self._class_indices(labels, n, "evaluation")
        probabilities = self._probabilities(X)
        route = np.argmax(probabilities, axis=1)
        confidence = probabilities.max(axis=1)
        mean_t = np.full((n, Y.shape[1]), np.nan)
        std_t = np.full_like(mean_t, np.nan)
        for key, rows in self._groups(route, n):
            mean_t[rows], std_t[rows] = self._transformed(key, X[rows], coverage)
        error = self._truth_transformed(Y) - mean_t
        predicted = np.isin(route, list(self.covered))

        result = {"bins": []}
        for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            inside = (confidence > lo) & (confidence <= hi)
            if b == 0:
                inside |= confidence == lo
            entry = {"range": [float(lo), float(hi)], "n_rows": int(inside.sum()),
                     "accuracy": float(np.mean(route[inside] == true[inside])) if inside.any() else float("nan"),
                     "predicted": float(np.mean(predicted[inside])) if inside.any() else float("nan"),
                     "outputs": {name: self._error_metrics(error[inside, j], std_t[inside, j])
                                 for j, name in enumerate(self.outputs.regression_names)}}
            result["bins"].append(entry)
        return result

    # ------------------------------------------------------------------
    # Saving and loading
    # ------------------------------------------------------------------

    @staticmethod
    def _set_dir(key) -> str:
        return "regressor" if key is None else f"regressor_class_{key}"

    def _class_keyed(self, mapping):
        """A dict keyed by class label as a list in category order (labels need not be strings)."""
        return [mapping.get(c) for c in self.class_output.categories]

    def _regression_to_json(self, regression):
        return [[("all" if k == "all" else self.class_output.to_index(k)), v] for k, v in regression.items()]

    def _regression_from_json(self, data, categories):
        return {("all" if k == "all" else categories[k]): v for k, v in data}

    def _report_to_json(self, report):
        if report is None:
            return None
        report = dict(report)
        if "recall" in report:
            report["recall"] = self._class_keyed(report["recall"])
        if "regression" in report:
            report["regression"] = self._regression_to_json(report["regression"])
        if "regression_by_coverage" in report:
            report["regression_by_coverage"] = [[c, self._regression_to_json(r)]
                                                for c, r in report["regression_by_coverage"]]
        return _json_safe(report)

    def _report_from_json(self, data):
        if data is None:
            return None
        report = dict(data)
        categories = self.class_output.categories if self.has_classifier else ()
        if "recall" in report:
            report["recall"] = {c: r for c, r in zip(categories, report["recall"]) if r is not None}
        if "confusion" in report:
            report["confusion"] = np.asarray(report["confusion"], dtype=int)
        if "regression" in report:
            report["regression"] = self._regression_from_json(report["regression"], categories)
        if "regression_by_coverage" in report:
            report["regression_by_coverage"] = [[c, self._regression_from_json(r, categories)]
                                                for c, r in report["regression_by_coverage"]]
        return report

    def save(self, directory) -> str:
        """
        Save into a directory (created if needed): component.json plus one
        subdirectory per model. Returns the directory.
        """
        if self.status == "unfitted":
            raise RuntimeError(f"{self.name} has not been fitted yet.")
        directory = os.fspath(directory)
        os.makedirs(directory, exist_ok=True)
        sets = []
        for key, rset in self.regressor_sets.items():
            rset.regressor.save(os.path.join(directory, self._set_dir(key)))
            sets.append({
                "key": key,
                "scalings": [s.to_dict() for s in rset.scalings],
                "calibrations": [[k, c.to_dict()] for k, c in rset.calibrations.items()],
                "n_runs": rset.n_runs, "n_rows": rset.n_rows, "split_validation": rset.split_validation,
                "correlation": None if rset.correlation is None else rset.correlation.to_dict(),
                "distance": None if rset.distance is None else rset.distance.to_dict(),
            })
            if rset.distance is not None:
                np.save(os.path.join(directory, f"{self._set_dir(key)}_training_inputs.npy"),
                        rset.distance.training_inputs)
        if self.classifier is not None:
            self.classifier.save(os.path.join(directory, "classifier"))
        has_classes = self.has_classifier
        info = {
            "format_version": FORMAT_VERSION,
            "label": self.label,
            "settings": {"min_runs": self.min_runs, "min_class_accuracy": self.min_class_accuracy,
                         "class_accuracy_metric": self.class_accuracy_metric,
                         "calibration": self.calibration, "coverages": list(self.coverages),
                         "min_split_runs": self.min_split_runs, "probability_calibration": self.probability_calibration,
                         "probability_calibration_rows": self.probability_calibration_rows,
                         "boundary_window": self.boundary_window, "single_regressor_set": self.single_regressor_set,
                         "regress_classes": None if self.regress_classes is None else list(self.regress_classes),
                         "distance_quantile": self.distance_quantile,
                         "boundary_groups": None if self.boundary_groups is None
                         else [list(g) for g in self.boundary_groups],
                         "random_state": self.random_state},
            "inputs": self.inputs._to_dict(),
            "outputs": self.outputs._to_dict(),
            "regressor_spec": self.regressor_spec.to_dict(),
            "classifier_spec": None if self.classifier_spec is None else self.classifier_spec.to_dict(),
            "class_calibration": None if self.class_calibration is None else self.class_calibration.to_dict(),
            "covered": [[i, k] for i, k in sorted(self.covered.items())],
            "classifier_split_validation": self.classifier_split_validation,
            "class_runs": self._class_keyed(self.class_runs) if has_classes else [],
            "class_rows": self._class_keyed(self.class_rows) if has_classes else [],
            "skipped": ([i for i, c in enumerate(self.class_output.categories) if c in self.skipped_classes]
                        if has_classes else []),
            "excluded": ([i for i, c in enumerate(self.class_output.categories) if c in self.excluded_classes]
                         if has_classes else []),
            "without_outputs": ([[i, self.classes_without_outputs[c]] for i, c in
                                 enumerate(self.class_output.categories) if c in self.classes_without_outputs]
                                if has_classes else []),
            "regressors_fitted": self.regressors_fitted,
            "regressor_sets": sets,
            "classifier_test": self._report_to_json(self.classifier_test),
            "test_report": self._report_to_json(self.test_report),
            "runs": {"training": sorted(self._used_runs["training"], key=str),
                     "validation": sorted(self._used_runs["validation"], key=str),
                     "test": sorted(self._test_runs, key=str)},
        }
        with open(os.path.join(directory, "component.json"), "w", encoding="utf-8") as f:
            json.dump(_json_safe(info), f, indent=2)
        return directory

    @classmethod
    def load(cls, directory) -> "EmulatorComponent":
        """
        Load an EmulatorComponent saved with save(). Scikit-learn models are
        stored with joblib, which can run code when loading: only load
        directories you trust.
        """
        directory = os.fspath(directory)
        with open(os.path.join(directory, "component.json"), "r", encoding="utf-8") as f:
            info = json.load(f)
        if info.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported component format_version {info.get('format_version')!r} "
                             f"(expected {FORMAT_VERSION}).")
        outputs = OutputSet._from_dict(info["outputs"])
        settings = info["settings"]
        component = cls(
            ParameterSet._from_dict(info["inputs"]), outputs,
            regressor=ModelSpec.from_dict(info["regressor_spec"]),
            classifier=ModelSpec.from_dict(info["classifier_spec"]) if info["classifier_spec"] else None,
            label=info["label"], **settings,
        )
        if component.has_classifier:
            categories = outputs.class_output.categories
            component.class_runs = dict(zip(categories, info["class_runs"]))
            component.class_rows = dict(zip(categories, info["class_rows"]))
            component.skipped_classes = {categories[i]: info["class_runs"][i] for i in info["skipped"]}
            component.classes_without_outputs = {categories[i]: list(names) for i, names in info["without_outputs"]}
            component.excluded_classes = tuple(categories[i] for i in info["excluded"])
            if os.path.isdir(os.path.join(directory, "classifier")):
                component.classifier = load_model(os.path.join(directory, "classifier"))
            if info["class_calibration"] is not None:
                kind = (TemperatureScaling if component.probability_calibration == "temperature"
                        else ProbabilityCalibration)
                component.class_calibration = kind.from_dict(info["class_calibration"])
            component.covered = {int(i): k for i, k in info["covered"]}
            component.classifier_split_validation = info["classifier_split_validation"]
        for entry in info["regressor_sets"]:
            key = entry["key"]
            distance = None
            if entry["distance"] is not None:
                inputs = np.load(os.path.join(directory, f"{cls._set_dir(key)}_training_inputs.npy"))
                distance = TrainingDistance.from_parts(inputs, entry["distance"])
            component.regressor_sets[key] = RegressorSet(
                load_model(os.path.join(directory, cls._set_dir(key))),
                [OutputScaling.from_dict(s) for s in entry["scalings"]],
                {k: Calibration.from_dict(c) for k, c in entry["calibrations"]},
                int(entry["n_runs"]), int(entry["n_rows"]), bool(entry["split_validation"]),
                None if entry["correlation"] is None else OutputCorrelation.from_dict(entry["correlation"]),
                distance,
            )
        component.regressors_fitted = info["regressors_fitted"]
        component.classifier_test = component._report_from_json(info["classifier_test"])
        component.test_report = component._report_from_json(info["test_report"])
        runs = info["runs"]
        component._used_runs = {"training": set(runs["training"]), "validation": set(runs["validation"])}
        component._test_runs = set(runs["test"])
        return component
