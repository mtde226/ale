#!/usr/bin/env python3
"""
Two pieces of an emulator's uncertainty beyond each output's own std.

OutputCorrelation
    The correlation between the errors of different outputs, so that the
    emulator covariance at a point theta is

        Sigma_em(theta) = D(theta) R D(theta),

    where D(theta) = diag(sigma_em,1(theta), ..., sigma_em,K(theta)) holds the
    K outputs' calibrated stds at theta and R is the K x K correlation matrix
    of their errors, taken to be the same at every theta. This is the
    separation of a covariance into standard deviations and correlations
    (Barnard, McCulloch & Meng 2000, Statistica Sinica 10, 1281), with the
    correlation held fixed across inputs as in separable multi-output
    emulators (Conti & O'Hagan 2010, J. Statist. Plann. Inference).

TrainingDistance
    How far a point lies from the training data, in the encoded unit box,
    compared with how far new runs typically lie from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

#: Smallest eigenvalue kept when repairing a correlation matrix that is not positive definite.
MIN_EIGENVALUE = 1e-6


# ======================================================================
# Correlation between output errors
# ======================================================================

def _pair_correlation(z_k, z_l, groups):
    """
    Correlation of two columns of standardised errors about zero, and its
    standard error with whole runs as the independent units.

    With z'_k = z_k / sqrt(mean of z_k^2) over the rows where both are known,
    the estimate is r = mean_i z'_ik z'_il, and its variance is the
    cluster-robust (sandwich) estimate

        Var(r) = G / (G - 1) * sum_g S_g^2 / N^2,   S_g = sum_{i in run g} (w_i - r),

    where w_i = z'_ik z'_il, N is the number of rows used, G the number of
    runs among them and S_g the summed deviation of run g's rows. Returns
    (r, se, N, G); r and se are NaN when fewer than 2 runs have both values.
    """
    ok = np.isfinite(z_k) & np.isfinite(z_l)
    n = int(ok.sum())
    if n == 0:
        return float("nan"), float("nan"), 0, 0
    a, b, g = z_k[ok], z_l[ok], groups[ok]
    scale = np.sqrt(np.mean(a * a) * np.mean(b * b))
    _, run = np.unique(np.asarray(g).astype(str), return_inverse=True)
    n_runs = int(run.max()) + 1
    if not scale > 0 or n_runs < 2:
        return float("nan"), float("nan"), n, n_runs
    w = a * b / scale
    r = float(np.mean(w))
    sums = np.bincount(run, weights=w - r, minlength=n_runs)
    variance = n_runs / (n_runs - 1) * float(np.sum(sums ** 2)) / n ** 2
    return r, float(np.sqrt(variance)), n, n_runs


# Methodology [NR-02] (discussed): error correlation of standardised errors about zero, Schafer-Strimmer shrinkage,
#   cluster-robust by run. See docs/necessary_reading.md.
def correlation_estimate(z, groups):
    """
    Pairwise correlations about zero of standardised errors z (n, K), with
    their standard errors, treating each run (groups) as one independent unit.

    Returns (R, SE, n_runs): R has 1 on the diagonal and NaN where a pair
    could not be estimated; SE has 0 on the diagonal; n_runs is the smallest
    number of runs behind any pair.
    """
    z = np.asarray(z, dtype=float)
    groups = np.asarray(groups).ravel()
    k = z.shape[1]
    R = np.eye(k)
    SE = np.zeros((k, k))
    n_runs = None
    for i in range(k):
        for j in range(i + 1, k):
            r, se, _, g = _pair_correlation(z[:, i], z[:, j], groups)
            R[i, j] = R[j, i] = r
            SE[i, j] = SE[j, i] = se
            n_runs = g if n_runs is None else min(n_runs, g)
    if n_runs is None:  # a single output
        _, run = np.unique(groups.astype(str), return_inverse=True)
        n_runs = int(run.max()) + 1 if run.size else 0
    return R, SE, int(n_runs)


# Methodology [NR-02] (discussed): repair to the nearest positive-definite correlation matrix. See
#   docs/necessary_reading.md.
def nearest_correlation(R) -> np.ndarray:
    """
    A valid (positive-definite) correlation matrix close to R: negative or
    tiny eigenvalues are raised to MIN_EIGENVALUE, then the diagonal is
    rescaled back to 1.
    """
    R = 0.5 * (R + R.T)
    values, vectors = np.linalg.eigh(R)
    if values.min() >= MIN_EIGENVALUE:
        return R
    fixed = (vectors * np.maximum(values, MIN_EIGENVALUE)) @ vectors.T
    d = np.sqrt(np.diag(fixed))
    fixed = fixed / np.outer(d, d)
    np.fill_diagonal(fixed, 1.0)
    return fixed


@dataclass
# Methodology [NR-02] (discussed): Sigma_em = D R D (stds times correlation). See docs/necessary_reading.md.
class OutputCorrelation:
    """
    The correlation matrix R of an emulator's output errors (see the module
    docstring), estimated from standardised errors on calibration runs.

    Estimate. With e_ik = y_ik - mu_ik the error of output k at calibration
    row i (truth minus prediction, transformed space) and s_ik the emulator's
    std there, the standardised errors are z_ik = e_ik / s_ik. Any per-output
    calibration factor cancels in a correlation, so one R serves every
    calibration. The raw estimate is the correlation about zero,

        Rhat_kl = sum_i z_ik z_il / sqrt(sum_i z_ik^2 * sum_i z_il^2),

    over the rows where both outputs are known (about zero, not the mean,
    because the prediction is the reference: a bias the two outputs share is
    part of the error).

    Shrinkage. R = (1 - lam) Rhat + lam I, with I the identity matrix and

        lam = sum_{k<l} SE_kl^2 / sum_{k<l} Rhat_kl^2   (clipped to [0, 1]),

    the optimal intensity for shrinking correlations towards zero (Schäfer &
    Strimmer 2005, Stat. Appl. Genet. Mol. Biol. 4, 32, after Ledoit & Wolf),
    where SE_kl is Rhat_kl's standard error with whole runs as the
    independent units (rows along a track are not independent). Few runs
    give a large lam. Pairs that could not be estimated are set to 0. The
    result is made positive definite if needed (nearest_correlation).

    Attributes
    ----------
    matrix : (K, K) array
        R, the shrunk, valid correlation matrix to use.
    raw : (K, K) array
        Rhat (NaN for pairs that could not be estimated).
    standard_error : (K, K) array
        SE of each Rhat_kl.
    shrinkage : float
        lam.
    n_runs : int
        Smallest number of runs behind any pair.
    """

    matrix: np.ndarray
    raw: np.ndarray
    standard_error: np.ndarray
    shrinkage: float
    n_runs: int

    @classmethod
    def fit(cls, errors, stds, groups) -> "OutputCorrelation":
        """
        Estimate from errors e (n, K) and stds s (n, K) of the same rows, in
        the same units, and the run ID of each row (groups).
        """
        errors, stds = np.asarray(errors, dtype=float), np.asarray(stds, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(stds > 0, errors / stds, np.nan)
        raw, se, n_runs = correlation_estimate(z, groups)
        k = raw.shape[0]
        upper = np.triu_indices(k, 1)
        known = np.isfinite(raw[upper]) & np.isfinite(se[upper])
        denominator = float(np.sum(raw[upper][known] ** 2))
        if k < 2:
            shrinkage = 0.0
        elif denominator == 0 or not known.any():
            shrinkage = 1.0
        else:
            shrinkage = float(np.clip(np.sum(se[upper][known] ** 2) / denominator, 0.0, 1.0))
        filled = np.where(np.isfinite(raw), raw, 0.0)
        np.fill_diagonal(filled, 1.0)
        matrix = nearest_correlation((1 - shrinkage) * filled + shrinkage * np.eye(k))
        return cls(matrix, raw, se, shrinkage, n_runs)

    def covariance(self, std) -> np.ndarray:
        """D R D for stds of shape (..., K): returns (..., K, K)."""
        std = np.asarray(std, dtype=float)
        return std[..., :, None] * self.matrix * std[..., None, :]

    def to_dict(self) -> dict:
        nan_to_none = lambda a: [[None if not np.isfinite(v) else float(v) for v in row] for row in a]  # noqa: E731
        return {"matrix": self.matrix.tolist(), "raw": nan_to_none(self.raw),
                "standard_error": nan_to_none(self.standard_error), "shrinkage": self.shrinkage,
                "n_runs": self.n_runs}

    @classmethod
    def from_dict(cls, data: dict) -> "OutputCorrelation":
        none_to_nan = lambda a: np.array([[np.nan if v is None else v for v in row] for row in a], float)  # noqa: E731
        return cls(np.asarray(data["matrix"], dtype=float), none_to_nan(data["raw"]),
                   none_to_nan(data["standard_error"]), float(data["shrinkage"]), int(data["n_runs"]))


# Methodology [NR-02] (discussed): correlation check on the independent test runs. See docs/necessary_reading.md.
def compare_correlations(reference: OutputCorrelation, errors, stds, groups, names) -> dict:
    """
    Check that R holds on other runs (e.g. test runs): estimate Rhat there and
    compare each pair with the calibration estimate,

        z_kl = (Rhat_test,kl - Rhat_cal,kl) / sqrt(SE_test,kl^2 + SE_cal,kl^2),

    where Rhat_test and SE_test come from the new runs and Rhat_cal, SE_cal
    from the calibration runs (unshrunk). |z_kl| well above ~3 means the
    correlation differs between the two sets, i.e. R is not the same across
    the input space. Returns per-pair values and a summary.
    """
    errors, stds = np.asarray(errors, dtype=float), np.asarray(stds, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(stds > 0, errors / stds, np.nan)
    test, se, n_runs = correlation_estimate(z, groups)
    k = test.shape[0]
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            combined = np.hypot(se[i, j], reference.standard_error[i, j])
            difference = test[i, j] - reference.raw[i, j]
            zz = difference / combined if combined > 0 else float("nan")
            pairs.append({"outputs": [names[i], names[j]], "calibration": float(reference.raw[i, j]),
                          "used": float(reference.matrix[i, j]), "test": float(test[i, j]),
                          "z": float(zz)})
    finite = [abs(p["z"]) for p in pairs if np.isfinite(p["z"])]
    return {"n_runs": n_runs, "pairs": pairs,
            "max_abs_z": max(finite) if finite else float("nan"),
            "n_pairs_above_3": int(sum(v > 3 for v in finite))}


# ======================================================================
# Distance to the training data
# ======================================================================

# Methodology [NR-12] (discussed): distance to training in the encoded unit box; threshold from the calibration rows'
#   95% quantile. See docs/necessary_reading.md.
class TrainingDistance:
    """
    Distance from points to the nearest training row, in the encoded unit box:

        d(x) = min_i || x - x_i ||_2,

    where x is the point's encoded input vector and x_i runs over the encoded
    inputs of the training rows. Each numeric input is encoded by
    ParameterSet.encode to [0, 1] across its bounds, in its own spacing
    (log10 for log-space parameters, linear otherwise), so d is a Euclidean
    distance in that spacing, with every input weighted by its full range;
    categorical inputs contribute one-hot coordinates.

    The reference is the distances of the calibration rows (from runs the
    regressor never trained on) to the training rows: they show how far a new
    run typically lies. A point is near the training data when
    d(x) <= d_ref, the ``quantile`` of those distances (default 0.95), and its
    distance ratio is d(x) / d_med, with d_med their median.
    """

    def __init__(self, training_inputs, reference_distances=None, quantile: float = 0.95):
        self.training_inputs = np.ascontiguousarray(training_inputs, dtype=float)
        self.quantile = float(quantile)
        self._tree = None
        self.threshold: Optional[float] = None
        self.median: Optional[float] = None
        if reference_distances is not None and len(reference_distances):
            reference = np.asarray(reference_distances, dtype=float)
            self.threshold = float(np.quantile(reference, self.quantile))
            self.median = float(np.median(reference))

    @property
    def tree(self):
        if self._tree is None:
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self.training_inputs)
        return self._tree

    def distance(self, X) -> np.ndarray:
        """d(x) for encoded points X (n, n_features)."""
        X = np.asarray(X, dtype=float)
        if X.shape[0] == 0:
            return np.empty(0)
        return self.tree.query(X, k=1)[0]

    def fit_reference(self, X_reference) -> "TrainingDistance":
        """Set the reference from the encoded calibration rows."""
        reference = self.distance(X_reference)
        if reference.size:
            self.threshold = float(np.quantile(reference, self.quantile))
            self.median = float(np.median(reference))
        return self

    def to_dict(self) -> dict:
        return {"threshold": self.threshold, "median": self.median, "quantile": self.quantile}

    @classmethod
    def from_parts(cls, training_inputs, info: dict) -> "TrainingDistance":
        distance = cls(training_inputs, quantile=info["quantile"])
        distance.threshold, distance.median = info["threshold"], info["median"]
        return distance
