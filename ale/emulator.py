#!/usr/bin/env python3
"""
Emulator: the whole emulator, holding one EmulatorComponent per combination
of the categorical inputs it is split by (or a single component).

Data
----
add_data takes a table (pandas DataFrame, or a dict of columns) whose column
names match the inputs (a ParameterSet), the outputs (an OutputSet: regression
outputs and, optionally, the class output) and, optionally, a run-ID column.
Without run IDs every row is its own run (e.g. one row per model). Data can
be added in batches (e.g. after each round of active learning); a run is
added in one batch, whole.

Splits
------
Every run gets one role, once, and keeps it: training, validation or test.
Roles are assigned per combination, so each component has all three.

* Cold start (a combination's first batch): ``test_fraction`` of its runs
  become test runs, chosen to be spread over the per-run parameters (a
  representative, space-filling subset: k-means clusters of the runs, the
  run nearest each cluster centre); ``validation_fraction`` become validation
  runs, chosen at random; the rest train.
* Later batches: the same fractions are kept for the combination as a whole
  (rounding is carried over, so the shares never drift). The new test runs
  are the new runs farthest from every existing test run (filling gaps in
  the test set's coverage); the new validation runs are chosen at random.

Test runs are spread out because their job is coverage; validation runs are
random because they set the calibrations, which should describe the points
the emulator is actually asked about. Combinations with fewer than 3 runs
train on all of them, with a warning (no validation or test runs yet).

Training
--------
train() fits the components whose data changed (or all). With
warm_start=True, neural networks start from the previous round's weights
(other algorithms always retrain from scratch); otherwise everything
retrains from scratch. Components run on the given devices, one after
another (parallel="sequential") or in one process per device
(parallel="processes"). A combination with fewer runs than its components'
min_runs is trained anyway, with min_runs lowered to 1 and a warning.

Test scores by batch
--------------------
Each combination's test runs are also scored by the batch that added them
(test_by_batch, in report()): the cold-start core, kept fixed so scores are
comparable from round to round, and the runs each later batch added in the
regions active learning explored.

Prediction
----------
predict sends each point to its combination's component. class_predictions
gives the per-class building blocks of a class-marginalised likelihood, and
mixture combines them into the class mixture's mean and variance.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import warnings
from dataclasses import dataclass, fields
from typing import Optional, Sequence

import numpy as np

from .algorithms import EmulatorWarning
from .component import (
    DEFAULT_MIN_RUNS, MIN_EXPERT_PROBABILITY, ComponentPrediction, EmulatorComponent, ModelSpec, _ROW_ID_PREFIX,
    _json_safe, _stable_bit,
)
from .output_set import OutputSet
from .parameter_set import ParameterSet

FORMAT_VERSION = 1
PARALLEL_MODES = ("sequential", "processes")
#: Algorithms whose options take a device.
_DEVICE_ALGORITHMS = ("neural_network", "sparse_gp")
#: Fewest runs a combination needs before any are held out for validation or testing.
MIN_RUNS_TO_SPLIT = 3


def _warn(message: str):
    warnings.warn(message, EmulatorWarning, stacklevel=3)


def _stable_int(*parts) -> int:
    """A stable integer seed from any values (the same in every session and process)."""
    import hashlib
    text = "|".join(f"{type(p).__name__}:{p}" for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") % (2 ** 63)


# ======================================================================
# Results
# ======================================================================

@dataclass
class EmulatorPrediction:
    """
    Predictions for n points, as ComponentPrediction (see there for each
    field), with the combination of each point and whether it has a component.
    Fields that no component returned are None.
    """

    mean: np.ndarray
    std: Optional[np.ndarray]
    has_regressor: np.ndarray
    has_component: np.ndarray
    combination: np.ndarray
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


@dataclass
class ClassPrediction:
    """
    Building blocks of a class-marginalised likelihood for n points, C
    classes and K regression outputs (see EmulatorComponent.class_predictions):
    probabilities (n, C), kept (n, C), mean and std (n, C, K), covariance
    (n, C, K, K) or None, samples (S, n, C, K) or None, all in the
    transformed space (log10 for log-space outputs); has_component (n,) and
    combination (n,) per point; classes and output_names label the axes.
    """

    classes: tuple
    output_names: tuple
    probabilities: np.ndarray
    kept: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    covariance: Optional[np.ndarray]
    samples: Optional[np.ndarray]
    has_component: np.ndarray
    combination: np.ndarray


@dataclass
class MixturePrediction:
    """
    The class mixture at n points, for K regression outputs, in the
    transformed space (log10 for log-space outputs), over the classes kept by
    the cumulative cutoff and accepted (see Emulator.mixture):

        mu_bar_k = sum_j w_j mu_jk,
        var_k = sum_j w_j s_jk^2 + sum_j w_j (mu_jk - mu_bar_k)^2,

    where j runs over those classes; w_j = p_j / sum_i p_i is class j's
    calibrated probability renormalised over them; mu_jk and s_jk are class j's
    mean and calibrated std of output k. The first sum is within_variance (the
    experts' own uncertainty), the second between_variance (their
    disagreement). With covariance, the matrix version
    sum_j w_j Sigma_j + sum_j w_j (mu_j - mu_bar)(mu_j - mu_bar)^T, with
    Sigma_j = D R D class j's covariance.

    Attributes
    ----------
    mean, std, within_variance, between_variance : (n, K) arrays
    covariance : (n, K, K) array or None
    weights : (n, C) array
        w_j (0 for classes not kept or not accepted).
    kept_probability : (n,) array
        sum of p_j over the kept accepted classes: the probability that the
        point is in an accepted class (up to the cutoff), the factor P(A | theta)
        of the class-marginalised likelihood.
    has_prediction : (n,) bool array
        False where no accepted class with a regressor is kept (all else NaN).
    """

    mean: np.ndarray
    std: np.ndarray
    within_variance: np.ndarray
    between_variance: np.ndarray
    covariance: Optional[np.ndarray]
    weights: np.ndarray
    kept_probability: np.ndarray
    has_prediction: np.ndarray
    classes: tuple
    output_names: tuple


# Methodology [NR-41] (discussed): class mixture: within- and between-class variance. See docs/necessary_reading.md.
def class_mixture(prediction: ClassPrediction) -> MixturePrediction:
    """The class mixture (see MixturePrediction) from class_predictions' building blocks."""
    p = np.where(prediction.kept, prediction.probabilities, 0.0)
    total = p.sum(axis=1)
    ok = total > 0
    w = np.zeros_like(p)
    w[ok] = p[ok] / total[ok, None]
    n, C, K = prediction.mean.shape
    mean = np.full((n, K), np.nan)
    within = np.full((n, K), np.nan)
    between = np.full((n, K), np.nan)
    mu = np.nan_to_num(prediction.mean[ok])           # (m, C, K); entries with w = 0 do not count
    sd = np.nan_to_num(prediction.std[ok])
    wk = w[ok][:, :, None]
    mean[ok] = np.sum(wk * mu, axis=1)
    within[ok] = np.sum(wk * sd ** 2, axis=1)
    deviation = mu - mean[ok][:, None, :]
    between[ok] = np.sum(wk * deviation ** 2, axis=1)
    covariance = None
    if prediction.covariance is not None:
        covariance = np.full((n, K, K), np.nan)
        cov = np.nan_to_num(prediction.covariance[ok])
        covariance[ok] = (np.einsum("mc,mckl->mkl", w[ok], cov)
                          + np.einsum("mc,mck,mcl->mkl", w[ok], deviation, deviation))
    return MixturePrediction(mean=mean, std=np.sqrt(within + between), within_variance=within,
                             between_variance=between, covariance=covariance, weights=w,
                             kept_probability=np.where(prediction.has_component, total, 0.0), has_prediction=ok,
                             classes=prediction.classes, output_names=prediction.output_names)


# ======================================================================
# Worker for parallel="processes" (must be importable at module level)
# ======================================================================

def _init_worker(threads: int):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    try:
        import torch
        torch.set_num_threads(threads)
    except ImportError:  # pragma: no cover
        pass


def _train_in_worker(jobs):
    """Train a list of components (one device's share) and save each; returns (index, path, warnings)."""
    out = []
    for job in jobs:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            component = EmulatorComponent(job["inputs"], job["outputs"], **job["options"])
            previous = EmulatorComponent.load(job["previous"]) if job["previous"] else None
            component.fit(*job["arrays"], warm_start=previous)
            component.save(job["save_to"])
        out.append((job["index"], job["save_to"], [str(w.message) for w in caught
                                                   if issubclass(w.category, Warning)]))
    return out


# ======================================================================
# Emulator
# ======================================================================

class Emulator:
    """
    The whole emulator (see the module docstring).

    Parameters
    ----------
    inputs : ParameterSet
        All ML inputs (column names of the data), including any categorical
        inputs it is split by.
    outputs : OutputSet
        Regression outputs and, optionally, one class output.
    split_by : sequence of str, optional
        Categorical inputs that define the components: one component per
        combination of their values. Default None: one component, with any
        categorical inputs one-hot encoded.
    run_id : str, optional
        Name of the run-ID column. Default None: every row is its own run.
    run_parameters : sequence of str, optional
        Inputs that are constant within a run (e.g. initial mass), over which
        the test runs are spread. Default: found from the first batch (the
        inputs, other than split_by, that never vary within a run).
    test_fraction, validation_fraction : float, optional
        Shares of each combination's runs held out for testing and for
        validation (early stopping and calibration), kept for every later
        batch. Default 0.15 each.
    regressor, classifier : ModelSpec, str or dict, optional
        Algorithms for every component (see EmulatorComponent).
    component_options : dict, optional
        Other EmulatorComponent settings for every component (min_runs,
        coverages, single_regressor_set, probability_calibration, ...).
    devices : sequence of str, optional
        Devices to train on, e.g. ["cpu"] (default) or ["cuda:0", "cuda:1"];
        components are assigned to them in turn. Applies to neural networks
        and sparse GPs; other algorithms use the CPU cores.
    parallel : {"sequential", "processes"}, optional
        Train components one after another (default), or in one process per
        device. Processes need the data and settings to be sent to each one,
        and the CPU cores are shared between them.
    warm_start_epochs : int, optional
        Maximum epochs for neural networks in warm-started rounds (a warm
        start usually needs far fewer). Default None: the same as a cold start.
    random_state : int, optional
        Seed for the splits and every component.
    """

    def __init__(self, inputs: ParameterSet, outputs: OutputSet, split_by: Optional[Sequence[str]] = None,
                 run_id: Optional[str] = None, run_parameters: Optional[Sequence[str]] = None,
                 test_fraction: float = 0.15, validation_fraction: float = 0.15,
                 regressor="neural_network", classifier="neural_network", component_options: Optional[dict] = None,
                 devices: Sequence[str] = ("cpu",), parallel: str = "sequential",
                 warm_start_epochs: Optional[int] = None, random_state: Optional[int] = None):
        if not isinstance(inputs, ParameterSet) or len(inputs) == 0:
            raise TypeError("inputs must be a non-empty ParameterSet.")
        if not isinstance(outputs, OutputSet) or len(outputs) == 0:
            raise TypeError("outputs must be a non-empty OutputSet.")
        clash = set(inputs.names) & set(outputs.names)
        if clash:
            raise ValueError(f"Inputs and outputs share column names {sorted(clash)}.")
        split_by = tuple(split_by or ())
        for name in split_by:
            if name not in inputs:
                raise ValueError(f"split_by names '{name}', which is not an input; inputs are {list(inputs.names)}.")
            if not inputs[name].is_categorical:
                raise ValueError(f"split_by input '{name}' must be categorical.")
        if run_id is not None and (run_id in inputs or run_id in outputs):
            raise ValueError(f"The run-ID column '{run_id}' clashes with an input or output name.")
        for name, value in (("test_fraction", test_fraction), ("validation_fraction", validation_fraction)):
            if not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1) (got {value}).")
        if test_fraction + validation_fraction >= 1:
            raise ValueError("test_fraction + validation_fraction must leave some runs for training.")
        if parallel not in PARALLEL_MODES:
            raise ValueError(f"parallel must be one of {PARALLEL_MODES} (got {parallel!r}).")
        devices = tuple(str(d) for d in devices)
        if not devices:
            raise ValueError("devices must name at least one device (e.g. ['cpu']).")
        if warm_start_epochs is not None and int(warm_start_epochs) < 1:
            raise ValueError("warm_start_epochs must be at least 1.")
        options = dict(component_options or {})
        reserved = {"regressor", "classifier", "label", "random_state"} & set(options)
        if reserved:
            raise ValueError(f"Set {sorted(reserved)} directly on the Emulator, not in component_options.")

        self.inputs, self.outputs = inputs, outputs
        self.split_by, self.run_id = split_by, run_id
        self.component_inputs = inputs.without(*split_by) if split_by else inputs
        if run_parameters is not None:
            run_parameters = tuple(run_parameters)
            unknown = [n for n in run_parameters if n not in self.component_inputs]
            if unknown:
                raise ValueError(f"run_parameters {unknown} are not inputs of the components.")
        self.run_parameters = run_parameters
        self.test_fraction, self.validation_fraction = float(test_fraction), float(validation_fraction)
        self.regressor_spec = ModelSpec.coerce(regressor)
        self.classifier_spec = None if classifier is None else ModelSpec.coerce(classifier)
        self.component_options = options
        self.devices, self.parallel = devices, parallel
        self.warm_start_epochs = None if warm_start_epochs is None else int(warm_start_epochs)
        self.random_state = random_state

        self._data = None                 # pandas DataFrame of every row, plus _run, _combination, _batch
        self.combinations: list = []      # combination tuples, in order of first appearance
        self.runs: dict = {}              # run key -> {"combination": index, "role": str, "batch": int}
        self.components: dict = {}        # combination index -> EmulatorComponent
        self.test_by_batch: dict = {}     # combination index -> test metrics per batch of test runs
        self.changed: set = set()         # combination indices with data added since their last training
        self.batches = 0

    # ------------------------------------------------------------------
    # Descriptions
    # ------------------------------------------------------------------

    @property
    def column_names(self) -> tuple:
        names = tuple(self.inputs.names) + tuple(self.outputs.names)
        return names + ((self.run_id,) if self.run_id else ())

    @property
    def n_rows(self) -> int:
        return 0 if self._data is None else len(self._data)

    def combination_label(self, index) -> dict:
        """The combination as a dict, e.g. {"network": "pp"} ({} without split_by)."""
        return dict(zip(self.split_by, self.combinations[index]))

    def role_counts(self) -> list:
        """Runs per role for each combination."""
        out = []
        for c, combination in enumerate(self.combinations):
            roles = [r["role"] for r in self.runs.values() if r["combination"] == c]
            out.append({"combination": self.combination_label(c), "training": roles.count("training"),
                        "validation": roles.count("validation"), "test": roles.count("test")})
        return out

    def __repr__(self):
        return (f"Emulator({len(self.combinations)} combination(s), {len(self.runs)} runs, {self.n_rows} rows, "
                f"{len(self.components)} trained component(s))")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def _as_frame(self, data):
        import pandas as pd
        if isinstance(data, pd.DataFrame):
            return data.reset_index(drop=True)
        if isinstance(data, dict):
            return pd.DataFrame(data)
        raise TypeError("data must be a pandas DataFrame or a dict of columns.")

    def _combination_of(self, frame) -> list:
        if not self.split_by:
            return [()] * len(frame)
        for name in self.split_by:
            known = np.asarray(self.inputs[name].contains(np.asarray(frame[name], dtype=object)), dtype=bool)
            if not known.all():
                bad = sorted(set(np.asarray(frame[name], dtype=object)[~known].tolist()), key=str)
                raise ValueError(f"Unknown values {bad} for split_by input '{name}'.")
        return list(zip(*(frame[name].tolist() for name in self.split_by)))

    def add_data(self, data, roles=None) -> list:
        """
        Add a batch of rows and give each new run its role (see the module
        docstring). Returns the runs per role added to each combination.

        Parameters
        ----------
        data : pandas DataFrame or dict of columns
        roles : sequence, optional
            One entry per row: "training", "validation", "test", or None to
            let the emulator choose. Every row of a run must agree. Runs with a
            given role keep it and count towards the shares; the emulator then
            only tops up the remaining shortfall of test and validation runs
            from the runs without one. Used by active learning, which chooses
            its test runs outside the acquisition (see ale.active).

        Raises
        ------
        ValueError
            For missing columns, unknown split_by values, runs already added,
            a run whose split_by values vary, or duplicate rows (the same run
            and inputs; the same inputs without run IDs).
        """
        import pandas as pd
        frame = self._as_frame(data)
        missing = [c for c in self.column_names if c not in frame.columns]
        if missing:
            raise ValueError(f"The data lacks columns {missing}.")
        if len(frame) == 0:
            return []
        frame = frame[list(self.column_names)].copy()
        input_names = list(self.inputs.names)

        if self.run_id:
            keys = frame[self.run_id].tolist()
            known = sorted({k for k in keys if k in self.runs}, key=str)
            if known:
                raise ValueError(f"{len(known)} run(s) were already added (e.g. {known[:3]}); a run is added once, "
                                 "whole.")
            duplicate = frame.duplicated(subset=[self.run_id] + input_names)
        else:
            # plain-text keys in the table (pandas mishandles the components' made-up-ID prefix); they are
            # converted to that prefix when passed to a component, which then treats each row as its own run
            keys = [f"row:{self.n_rows + i}" for i in range(len(frame))]
            duplicate = frame.duplicated(subset=input_names)
            if self._data is not None:
                old = self._data[input_names].drop_duplicates()
                duplicate |= frame[input_names].merge(old, how="left", indicator=True)["_merge"].eq("both").to_numpy()
        if duplicate.any():
            raise ValueError(f"{int(duplicate.sum())} duplicate row(s) (the same {'run and ' if self.run_id else ''}"
                             "inputs as another row); remove them first.")

        combos = self._combination_of(frame)
        frame["_run"] = keys
        explicit = {}
        if roles is not None:
            roles = list(roles)
            if len(roles) != len(frame):
                raise ValueError(f"roles has {len(roles)} entries for {len(frame)} rows.")
            for key, role in zip(keys, roles):
                if role is None or (isinstance(role, float) and np.isnan(role)):
                    role = None
                elif role not in ("training", "validation", "test"):
                    raise ValueError(f"Unknown role {role!r}; use 'training', 'validation', 'test' or None.")
                if explicit.get(key, role) != role:
                    raise ValueError(f"Run {key!r} has rows with different roles.")
                explicit[key] = role
            explicit = {k: r for k, r in explicit.items() if r is not None}
        frame["_batch"] = self.batches
        index_of = {c: i for i, c in enumerate(self.combinations)}
        combo_index = []
        for combination in combos:
            if combination not in index_of:
                index_of[combination] = len(self.combinations)
                self.combinations.append(combination)
            combo_index.append(index_of[combination])
        frame["_combination"] = combo_index
        per_run = frame.groupby("_run", sort=False)["_combination"].nunique()
        if (per_run > 1).any():
            bad = per_run[per_run > 1].index.tolist()[:3]
            raise ValueError(f"Runs {bad} have more than one value of the split_by inputs; a run belongs to one "
                             "combination.")
        outside = ~np.asarray(self.inputs.contains(self._input_values(frame, self.inputs)), dtype=bool)
        if outside.any():
            _warn(f"{int(outside.sum())} row(s) have inputs outside the parameter bounds; the emulator will be "
                  "extrapolating its own training data there.")

        if self.run_parameters is None:
            self.run_parameters = self._detect_run_parameters(frame)
        added = self._assign_roles(frame, explicit)
        self._data = frame if self._data is None else pd.concat([self._data, frame], ignore_index=True)
        self.batches += 1
        return added

    def _input_values(self, frame, parameter_set) -> np.ndarray:
        dtype = object if any(p.is_categorical for p in parameter_set) else float
        return frame[list(parameter_set.names)].to_numpy(dtype=dtype)

    def _detect_run_parameters(self, frame) -> tuple:
        """The component inputs that never vary within a run (all of them for one-row runs)."""
        names = list(self.component_inputs.names)
        varies = frame.groupby("_run", sort=False)[names].nunique(dropna=False).max()
        return tuple(n for n in names if varies[n] <= 1)

    def _run_coordinates(self, frame, runs) -> np.ndarray:
        """Each run's position in the unit box of the run parameters (mean over its rows)."""
        names = list(self.run_parameters) or list(self.component_inputs.names)
        subset = self.component_inputs.subset(names)
        encoded = subset.encode(self._input_values(frame, subset))
        if encoded.ndim == 1:
            encoded = encoded[:, None]
        by_run = {}
        for key, row in zip(frame["_run"].tolist(), encoded):
            by_run.setdefault(key, []).append(row)
        return np.array([np.mean(by_run[r], axis=0) for r in runs])

    def _representative(self, coords, k, seed) -> list:
        """k spread-out runs: k-means clusters of the coordinates, the run nearest each centre."""
        from sklearn.cluster import KMeans
        if k >= len(coords):
            return list(range(len(coords)))
        centres = KMeans(n_clusters=k, n_init=10, random_state=seed % (2 ** 31)).fit(coords).cluster_centers_
        chosen = []
        for centre in centres:
            order = np.argsort(np.linalg.norm(coords - centre, axis=1))
            chosen.append(next(int(i) for i in order if int(i) not in chosen))
        return chosen

    @staticmethod
    def _gap_filling(coords, existing, k) -> list:
        """k runs, chosen one by one as the run farthest from every test run so far (maximin)."""
        chosen = []
        nearest = np.min(np.linalg.norm(coords[:, None, :] - existing[None, :, :], axis=2), axis=1) \
            if len(existing) else np.full(len(coords), np.inf)
        for _ in range(min(k, len(coords))):
            masked = np.where(np.isin(np.arange(len(coords)), chosen), -np.inf, nearest)
            i = int(np.argmax(masked))
            chosen.append(i)
            nearest = np.minimum(nearest, np.linalg.norm(coords - coords[i], axis=1))
        return chosen

    # Methodology [NR-05] (discussed): run roles: test (k-means representatives at cold start, gap-filling later),
    #   validation at random, cumulative fractions; explicit roles from active learning (NR-33). See
    #   docs/necessary_reading.md.
    def _assign_roles(self, frame, explicit=None) -> list:
        explicit = explicit or {}
        added = []
        for c in sorted(set(frame["_combination"].tolist())):
            rows = frame[frame["_combination"] == c]
            new_runs = list(dict.fromkeys(rows["_run"].tolist()))
            before = [k for k, r in self.runs.items() if r["combination"] == c]
            n_after = len(before) + len(new_runs)
            given = {r: explicit[r] for r in new_runs if r in explicit}
            n_test = sum(self.runs[k]["role"] == "test" for k in before) + list(given.values()).count("test")
            n_val = sum(self.runs[k]["role"] == "validation" for k in before) + \
                list(given.values()).count("validation")
            roles = {r: given.get(r, "training") for r in new_runs}
            free = [r for r in new_runs if r not in given]
            if given:
                before = before + [r for r in given if given[r] == "test"]
            if free and n_after >= MIN_RUNS_TO_SPLIT:
                # cumulative targets, so rounding never lets the shares drift between batches
                k_test = int(np.clip(round(self.test_fraction * n_after) - n_test, 0, len(free)))
                k_val = int(np.clip(round(self.validation_fraction * n_after) - n_val, 0, len(free) - k_test))
                seed = _stable_int(self.random_state, c, self.batches)
                free_rows = rows[rows["_run"].isin(free)]
                coords = self._run_coordinates(free_rows, free)
                if k_test:
                    if n_test == 0:
                        picked = self._representative(coords, k_test, seed)
                    else:
                        old = [k for k in before if k in self.runs and self.runs[k]["role"] == "test"]
                        new = [k for k in before if k in given]
                        parts = []
                        if old:
                            parts.append(self._run_coordinates(self._data[self._data["_run"].isin(old)], old))
                        if new:
                            parts.append(self._run_coordinates(rows[rows["_run"].isin(new)], new))
                        picked = self._gap_filling(coords, np.vstack(parts), k_test)
                    for i in picked:
                        roles[free[i]] = "test"
                rest = [r for r in free if roles[r] == "training"]
                rng = np.random.default_rng(seed)
                for i in rng.permutation(len(rest))[:k_val]:
                    roles[rest[int(i)]] = "validation"
            elif free:
                _warn(f"Combination {self.combination_label(c) or '(all)'} has only {n_after} run(s); they all train, "
                      "with no validation or test runs yet.")
            for r in new_runs:
                self.runs[r] = {"combination": c, "role": roles[r], "batch": self.batches}
            self.changed.add(c)
            counts = list(roles.values())
            added.append({"combination": self.combination_label(c), "training": counts.count("training"),
                          "validation": counts.count("validation"), "test": counts.count("test")})
        return added

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _spec_for(self, spec, device, warm):
        if spec is None:
            return None
        options = dict(spec.options)
        if spec.name in _DEVICE_ALGORITHMS:
            options["device"] = device
        if warm and self.warm_start_epochs is not None and spec.name == "neural_network":
            options["max_epochs"] = self.warm_start_epochs
        return ModelSpec(spec.name, spec.n_members, spec.bootstrap, options)

    def _arrays(self, c):
        """The fit() arguments of combination c: training, validation and test rows."""
        rows = self._data[self._data["_combination"] == c]
        role = rows["_run"].map(lambda r: self.runs[r]["role"]).to_numpy()
        values = self._input_values(rows, self.component_inputs)
        Y = rows[list(self.outputs.regression_names)].to_numpy(dtype=float) if self.outputs.regression_names \
            else None
        labels = rows[self.outputs.class_output.name].to_numpy(dtype=object) if self.outputs.class_output else None
        ids = rows["_run"].to_numpy(dtype=object)
        if self.run_id is None:
            ids = np.array([_ROW_ID_PREFIX + k for k in ids], dtype=object)
        out = []
        for name in ("training", "validation", "test"):
            m = role == name
            if not m.any():
                out.extend([None, None, None, None])
                continue
            out.extend([values[m], None if Y is None else Y[m], None if labels is None else labels[m], ids[m]])
        # fit(values, Y, run_ids, labels, val_values, val_Y, val_labels, val_run_ids, test_values, test_Y, ...)
        tr, va, te = out[0:4], out[4:8], out[8:12]
        return [tr[0], tr[1], tr[3], tr[2], va[0], va[1], va[2], va[3], te[0], te[1], te[2], te[3]], role

    def _component_options(self, c, device, warm, role):
        options = dict(self.component_options)
        options["regressor"] = self._spec_for(self.regressor_spec, device, warm)
        options["classifier"] = self._spec_for(self.classifier_spec, device, warm)
        options["label"] = self.combination_label(c)
        options["random_state"] = _stable_int(self.random_state, "component", c)
        n_train = len({r for r, v in self.runs.items() if v["combination"] == c and v["role"] == "training"})
        min_runs = int(options.get("min_runs", DEFAULT_MIN_RUNS))
        if n_train < min_runs:
            _warn(f"Combination {self.combination_label(c) or '(all)'} has {n_train} training run(s), fewer than "
                  f"min_runs={min_runs}; it is trained anyway (min_runs lowered to 1), so expect poor accuracy.")
            options["min_runs"] = 1
        if options.get("min_class_accuracy") is not None and not (role == "test").any():
            _warn(f"Combination {self.combination_label(c) or '(all)'} has no test runs yet, so its classifier "
                  "cannot be gated by min_class_accuracy; trained without the gate.")
            options["min_class_accuracy"] = None
        return options

    def train(self, warm_start: bool = False, only_changed: bool = True) -> "Emulator":
        """
        Fit the components.

        Parameters
        ----------
        warm_start : bool, optional
            Start neural networks from the previous round's weights (where the
            component was trained before). Default False: everything retrains
            from scratch.
        only_changed : bool, optional
            Only (re)train combinations with data added since their last
            training. Default True.
        """
        if self._data is None:
            raise RuntimeError("Add data before training.")
        todo = [c for c in range(len(self.combinations))
                if not only_changed or c in self.changed or c not in self.components]
        jobs = []
        for n, c in enumerate(todo):
            device = self.devices[n % len(self.devices)]
            previous = self.components.get(c) if warm_start else None
            arrays, role = self._arrays(c)
            jobs.append({"index": c, "device": device, "arrays": arrays, "previous": previous,
                         "options": self._component_options(c, device, previous is not None, role)})
        if self.parallel == "processes" and len(jobs) > 1 and len(self.devices) > 1:
            self._train_processes(jobs)
        else:
            for job in jobs:
                component = EmulatorComponent(self.component_inputs, self.outputs, **job["options"])
                component.fit(*job["arrays"], warm_start=job["previous"])
                self.components[job["index"]] = component
        for c in todo:
            self.test_by_batch[c] = self._score_by_batch(c)
        self.changed -= set(todo)
        return self

    def _score_by_batch(self, c) -> list:
        """
        Combination c's test runs scored separately by the batch that added
        them (component.evaluate on those rows). The first entry is the
        cold-start core ("core": True); later entries are the gap-filling test
        runs of each later batch. Every entry has "batch", "n_runs", "core"
        and the metrics of EmulatorComponent.evaluate.
        """
        component = self.components.get(c)
        if component is None or not component.fitted:
            return []
        rows = self._data[self._data["_combination"] == c]
        info = rows["_run"].map(lambda r: self.runs[r])
        is_test = info.map(lambda v: v["role"] == "test").to_numpy()
        if not is_test.any():
            return []
        batch = info.map(lambda v: v["batch"]).to_numpy()
        values = self._input_values(rows, self.component_inputs)
        Y = rows[list(self.outputs.regression_names)].to_numpy(dtype=float) if self.outputs.regression_names \
            else None
        labels = rows[self.outputs.class_output.name].to_numpy(dtype=object) if self.outputs.class_output else None
        out = []
        batches = sorted(set(batch[is_test].tolist()))
        for b in batches:
            m = is_test & (batch == b)
            entry = component.evaluate(values[m], None if Y is None else Y[m], None if labels is None else labels[m])
            entry.update({"batch": int(b), "n_runs": int(rows["_run"][m].nunique()), "core": b == batches[0]})
            out.append(entry)
        return out

    # Methodology [NR-42] (discussed): one process per device (spawn); an engineering choice. See
    #   docs/necessary_reading.md.
    def _train_processes(self, jobs):
        """One process per device, each training its share of the components in turn."""
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        workdir = tempfile.mkdtemp(prefix="ale_train_")
        try:
            per_device = {d: [] for d in self.devices}
            for job in jobs:
                previous = None
                if job["previous"] is not None:
                    previous = job["previous"].save(os.path.join(workdir, f"previous_{job['index']}"))
                options = dict(job["options"])
                for name in ("regressor", "classifier"):  # specs travel as plain dicts (picklable)
                    if options[name] is not None:
                        options[name] = options[name].to_dict()
                per_device[job["device"]].append({
                    "index": job["index"], "inputs": self.component_inputs, "outputs": self.outputs,
                    "options": options, "arrays": job["arrays"], "previous": previous,
                    "save_to": os.path.join(workdir, f"trained_{job['index']}")})
            groups = [g for g in per_device.values() if g]
            threads = max(1, (os.cpu_count() or 1) // len(groups))
            context = multiprocessing.get_context("spawn")  # CUDA cannot be used in forked processes
            with ProcessPoolExecutor(max_workers=len(groups), mp_context=context, initializer=_init_worker,
                                     initargs=(threads,)) as pool:
                results = [future.result() for future in [pool.submit(_train_in_worker, g) for g in groups]]
            for result in results:
                for index, path, messages in result:
                    for message in messages:
                        _warn(f"[{self.combination_label(index) or 'all'}] {message}")
                    self.components[index] = EmulatorComponent.load(path)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _points(self, values):
        """(component input values, combination index per point or -1) from a table or an array."""
        import pandas as pd
        if isinstance(values, (pd.DataFrame, dict)):
            frame = self._as_frame(values)
            missing = [n for n in self.inputs.names if n not in frame.columns]
            if missing:
                raise ValueError(f"The points lack input columns {missing}.")
        else:
            array, _ = self.inputs._as_values(values)
            frame = pd.DataFrame({n: self.inputs._column(array, j) for j, n in enumerate(self.inputs.names)})
        combos = self._combination_of(frame) if self.split_by else [()] * len(frame)
        index_of = {c: i for i, c in enumerate(self.combinations)}
        combo_index = np.array([index_of.get(c, -1) for c in combos], dtype=int)
        return self._input_values(frame, self.component_inputs), combo_index, combos

    def predict(self, values, **options) -> EmulatorPrediction:
        """
        Predict each point with its combination's component; options are
        passed to EmulatorComponent.predict (return_std, coverage, classes,
        class_uncertainty, expert_disagreement, return_covariance, distance,
        warn, ...). Points whose combination has no trained component get NaN
        and has_component False.
        """
        values, combo_index, combos = self._points(values)
        n, n_out = len(combo_index), len(self.outputs.regression_outputs)
        combination = np.empty(n, dtype=object)
        combination[:] = [dict(zip(self.split_by, c)) for c in combos]
        has_component = np.isin(combo_index, list(self.components))
        result = EmulatorPrediction(mean=np.full((n, n_out), np.nan),
                                    std=None if options.get("return_std", True) is False else np.full((n, n_out), np.nan),
                                    has_regressor=np.zeros(n, dtype=bool), has_component=has_component,
                                    combination=combination, inputs_in_bounds=np.zeros(n, dtype=bool))
        for c, component in self.components.items():
            rows = np.flatnonzero(combo_index == c)
            if rows.size == 0:
                continue
            part = component.predict(values[rows], **options)
            for f in fields(ComponentPrediction):
                value = getattr(part, f.name)
                if value is None:
                    continue
                if f.name == "coverage":
                    result.coverage = value
                    continue
                current = getattr(result, f.name)
                if current is None:
                    value = np.asarray(value)
                    if value.dtype == bool:
                        fill = False
                    elif value.dtype.kind in "iu":
                        fill = -1  # e.g. class_index: -1 where there is no prediction
                    elif value.dtype == object:
                        fill = None
                    else:
                        fill = np.nan
                    current = np.full((n,) + value.shape[1:], fill, dtype=value.dtype)
                    setattr(result, f.name, current)
                current[rows] = value
        return result

    # Methodology [NR-01] (discussed): class-marginalised likelihood building blocks. See docs/necessary_reading.md.
    def class_predictions(self, values, accepted=None, cutoff: float = MIN_EXPERT_PROBABILITY,
                          coverage: Optional[float] = None, covariance: bool = True, n_samples: int = 0,
                          rng=0, warn: bool = True) -> ClassPrediction:
        """
        The per-class building blocks of a class-marginalised likelihood for
        every point (see EmulatorComponent.class_predictions): for the classes
        kept by the cumulative cutoff, and accepted if given, their calibrated
        probability, mean, std, covariance and (with n_samples) coherent
        samples, in the transformed space. Points without a component have
        nothing kept.
        """
        values, combo_index, combos = self._points(values)
        n, K = len(combo_index), len(self.outputs.regression_outputs)
        classes = tuple(self.outputs.class_output.categories) if self.outputs.class_output else ("all",)
        C = len(classes)
        out = ClassPrediction(classes=classes, output_names=tuple(self.outputs.regression_names),
                              probabilities=np.full((n, C), np.nan), kept=np.zeros((n, C), dtype=bool),
                              mean=np.full((n, C, K), np.nan), std=np.full((n, C, K), np.nan),
                              covariance=np.full((n, C, K, K), np.nan) if covariance else None, samples=None,
                              has_component=np.isin(combo_index, list(self.components)),
                              combination=np.array([dict(zip(self.split_by, c)) for c in combos], dtype=object))
        for c, component in self.components.items():
            rows = np.flatnonzero(combo_index == c)
            if rows.size == 0:
                continue
            part = component.class_predictions(values[rows], accepted, cutoff, coverage, covariance, n_samples, rng,
                                               warn)
            out.probabilities[rows] = part["probabilities"]
            out.kept[rows] = part["kept"]
            out.mean[rows], out.std[rows] = part["mean"], part["std"]
            if covariance:
                out.covariance[rows] = part["covariance"]
            if part["samples"] is not None:
                if out.samples is None:
                    out.samples = np.full((part["samples"].shape[0], n, C, K), np.nan)
                s = min(out.samples.shape[0], part["samples"].shape[0])
                out.samples[:s, rows] = part["samples"][:s]
        return out

    def mixture(self, values, accepted=None, cutoff: float = MIN_EXPERT_PROBABILITY,
                coverage: Optional[float] = None, covariance: bool = False, warn: bool = True) -> MixturePrediction:
        """
        The class mixture at each point (see MixturePrediction): the mean and
        variance of the outputs over the kept, accepted classes, weighted by
        their calibrated probabilities, split into the experts' own variance
        and their disagreement. For the active-learning stopping test
        (std <= f * sigma_obs) and the inference likelihood.
        """
        return class_mixture(self.class_predictions(values, accepted, cutoff, coverage, covariance, 0, 0, warn))

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    def report(self) -> dict:
        """Settings, runs per role, and each component's summary and test report."""
        counts = self.role_counts()
        combinations = []
        for c in range(len(self.combinations)):
            component = self.components.get(c)
            combinations.append({
                "combination": self.combination_label(c), "runs": counts[c],
                "trained": component is not None, "needs_training": c in self.changed or component is None,
                "summary": None if component is None else component.summary(),
                "test_report": None if component is None else component.test_report,
                "test_by_batch": self.test_by_batch.get(c, []),
            })
        return {"n_rows": self.n_rows, "n_runs": len(self.runs), "batches": self.batches,
                "test_fraction": self.test_fraction, "validation_fraction": self.validation_fraction,
                "run_parameters": list(self.run_parameters or ()), "combinations": combinations}

    # ------------------------------------------------------------------
    # Saving and loading
    # ------------------------------------------------------------------

    def save(self, directory) -> str:
        """
        Save into a directory: emulator.json (settings, run roles), the data
        (data.npz for numeric columns, data_columns.json for the others) and
        one subdirectory per trained component. Returns the directory.
        """
        directory = os.fspath(directory)
        os.makedirs(directory, exist_ok=True)
        from pandas.api.types import is_bool_dtype, is_numeric_dtype
        numeric, other = {}, {}
        if self._data is not None:
            for name in self._data.columns:
                column = self._data[name]
                if name != "_run" and is_numeric_dtype(column.dtype) and not is_bool_dtype(column.dtype):
                    numeric[name] = column.to_numpy()
                else:
                    other[name] = _json_safe(column.tolist())
        np.savez(os.path.join(directory, "data.npz"), **numeric)
        with open(os.path.join(directory, "data_columns.json"), "w", encoding="utf-8") as f:
            json.dump({"order": [] if self._data is None else list(self._data.columns), "columns": other}, f)
        components = {}
        for c, component in self.components.items():
            path = os.path.join(directory, "components", str(c))
            if os.path.isdir(path):
                shutil.rmtree(path)
            component.save(path)
            components[str(c)] = f"components/{c}"
        info = {
            "format_version": FORMAT_VERSION,
            "inputs": self.inputs._to_dict(), "outputs": self.outputs._to_dict(),
            "settings": {"split_by": list(self.split_by), "run_id": self.run_id,
                         "run_parameters": None if self.run_parameters is None else list(self.run_parameters),
                         "test_fraction": self.test_fraction, "validation_fraction": self.validation_fraction,
                         "regressor": self.regressor_spec.to_dict(),
                         "classifier": None if self.classifier_spec is None else self.classifier_spec.to_dict(),
                         "component_options": self.component_options, "devices": list(self.devices),
                         "parallel": self.parallel, "warm_start_epochs": self.warm_start_epochs,
                         "random_state": self.random_state},
            "combinations": [list(c) for c in self.combinations],
            "runs": [[k, v["combination"], v["role"], v["batch"]] for k, v in self.runs.items()],
            "components": components, "changed": sorted(self.changed), "batches": self.batches,
            "test_by_batch": [[c, self._batch_scores_to_json(c)] for c in sorted(self.test_by_batch)],
        }
        with open(os.path.join(directory, "emulator.json"), "w", encoding="utf-8") as f:
            json.dump(_json_safe(info), f, indent=2)
        return directory

    @classmethod
    def load(cls, directory) -> "Emulator":
        """Load an Emulator saved with save() (only load directories you trust)."""
        import pandas as pd
        directory = os.fspath(directory)
        with open(os.path.join(directory, "emulator.json"), "r", encoding="utf-8") as f:
            info = json.load(f)
        if info.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported emulator format_version {info.get('format_version')!r} "
                             f"(expected {FORMAT_VERSION}).")
        settings = dict(info["settings"])
        regressor = ModelSpec.from_dict(settings.pop("regressor"))
        classifier = settings.pop("classifier")
        emulator = cls(ParameterSet._from_dict(info["inputs"]), OutputSet._from_dict(info["outputs"]),
                       regressor=regressor, classifier=None if classifier is None else ModelSpec.from_dict(classifier),
                       **settings)
        emulator.combinations = [tuple(c) for c in info["combinations"]]
        emulator.runs = {k: {"combination": c, "role": role, "batch": b} for k, c, role, b in info["runs"]}
        emulator.changed, emulator.batches = set(info["changed"]), info["batches"]
        with open(os.path.join(directory, "data_columns.json"), "r", encoding="utf-8") as f:
            columns = json.load(f)
        if columns["order"]:
            numeric = np.load(os.path.join(directory, "data.npz"), allow_pickle=False)
            data = {name: (numeric[name] if name in numeric.files else columns["columns"][name])
                    for name in columns["order"]}
            emulator._data = pd.DataFrame(data)[columns["order"]]
        for c, path in info["components"].items():
            emulator.components[int(c)] = EmulatorComponent.load(os.path.join(directory, path))
        for c, entries in info.get("test_by_batch", []):
            emulator.test_by_batch[int(c)] = emulator._batch_scores_from_json(int(c), entries)
        return emulator

    def _batch_scores_to_json(self, c):
        component = self.components.get(c)
        return [component._report_to_json(e) if component is not None else _json_safe(e)
                for e in self.test_by_batch[c]]

    def _batch_scores_from_json(self, c, entries):
        component = self.components.get(c)
        return [component._report_from_json(e) if component is not None else e for e in entries]
