"""
What the emulator must be accurate for: observed objects (observation mode)
or user tolerances (threshold mode), and the stopping tests.

Observation mode
----------------
K objects, each with a value and a standard deviation for every output
(the outputs are independent, so the observational covariance is diagonal,
Sigma_obs = diag(sigma_l^2)). The regressors predict the simulator outputs
only, never the observational error. For one object, the log-likelihood of
theta under hard routing is

    log L(theta) = -1/2 r^T (Sigma_obs + Sigma_em(theta))^-1 r
                   - 1/2 log det(2 pi (Sigma_obs + Sigma_em(theta)))

with r = y_obs - mu(theta) (transformed space) and Sigma_em = D R D the
calibrated emulator covariance. Observed values say where accuracy is needed
(the posterior); sigma_obs x f says how accurate (default f = 0.1).

Threshold mode
--------------
No observations: a tolerance t_l per output; stopping requires
sigma_em,l(theta) <= t_l over a reference distribution of theta (the prior by
default, or user draws / a sampler). Tolerances are absolute in the
emulator's transformed space (e.g. dex for log outputs, magnitudes), or
relative ("1% of L"), converted automatically. By default they apply to the
calibrated 1-sigma error; tolerance_coverage=0.95 compares the 95% half-width
instead.

Methodology (discussed): f = 0.1, the q = 95% quantile, sigma conversion to
log space, threshold mode, stricter-of when both are given, per-class 99%
recall and precision with Wilson bounds and the rule of three. See
"Necessary reading".
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Callable, Optional, Sequence, Union

import numpy as np

#: Default allowed ratio of emulator error to observational error.
DEFAULT_F = 0.1
#: Default quantile over the posterior / reference samples.
DEFAULT_QUANTILE = 0.95
#: One-sigma coverage of a normal distribution.
ONE_SIGMA = 0.6826894921370859


def _transformed_values(output, values):
    return np.asarray(output.transform(np.asarray(values, float)), float)


# Methodology [NR-34] (discussed): objects with value and sigma per output; diagonal Sigma_obs; first-order log
#   conversion; likelihood with Sigma_obs + Sigma_em (NR-01). See docs/necessary_reading.md.
class Observations:
    """
    Observed objects (observation mode).

    Parameters
    ----------
    data : pandas DataFrame or dict of columns
        One row per object.
    errors : dict
        Output name -> column of its standard deviation, e.g.
        {"L": "sigma_L", "Teff": "sigma_Teff", "R": "sigma_R"}. The value
        column is the output's own name. Every regression output needs one.
    outputs : OutputSet
        The emulator's outputs (for each output's transform).
    errors_in : {"physical", "transformed"}, optional
        Whether values and stds are in physical units (default; converted to
        the transformed space, for a log-space output to first order:
        sigma_log10 = sigma / (y ln 10)) or already transformed.
    weights : sequence, optional
        One weight per object (default equal), used when objects share a
        batch.
    f : float or dict, optional
        Allowed ratio sigma_em / sigma_obs per output. Default 0.1.
    """

    def __init__(self, data, errors: dict, outputs, errors_in: str = "physical", weights=None,
                 f: Union[float, dict] = DEFAULT_F):
        import pandas as pd
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        self.names = tuple(outputs.regression_names)
        missing = [n for n in self.names if n not in errors]
        if missing:
            raise ValueError(f"No error column given for outputs {missing}.")
        if errors_in not in ("physical", "transformed"):
            raise ValueError("errors_in must be 'physical' or 'transformed'.")
        values, sigmas = [], []
        for o in outputs.regression_outputs:
            y = frame[o.name].to_numpy(float)
            s = frame[errors[o.name]].to_numpy(float)
            if np.any(~np.isfinite(y)) or np.any(~(s > 0)):
                raise ValueError(f"Output '{o.name}': every object needs a finite value and a positive error.")
            if errors_in == "physical":
                if o.log_space:
                    s = s / (y * math.log(10.0))  # first-order conversion to log10 units
                y = _transformed_values(o, y)
            values.append(y)
            sigmas.append(s)
        self.values = np.column_stack(values)            # (J, K) transformed
        self.sigma = np.column_stack(sigmas)             # (J, K) transformed
        self.n_objects = self.values.shape[0]
        self.weights = np.ones(self.n_objects) if weights is None else np.asarray(weights, float)
        if self.weights.shape != (self.n_objects,):
            raise ValueError("weights needs one entry per object.")
        self.f = np.array([f.get(n, DEFAULT_F) if isinstance(f, dict) else f for n in self.names], float)
        self.errors_in = errors_in
        self.conversions = {o.name: ("first-order log10" if (o.log_space and errors_in == "physical") else "none")
                            for o in outputs.regression_outputs}

    def allowed(self) -> np.ndarray:
        """(J, K) allowed emulator std per object and output: f_l x sigma_obs,l."""
        return self.sigma * self.f

    def log_likelihood(self, mean, covariance, objects=None) -> np.ndarray:
        """
        (n, J) log-likelihood of each object at n points, from the emulator
        mean (n, K) and covariance (n, K, K) (transformed space, hard routing).
        Points without a prediction get -inf.
        """
        objects = range(self.n_objects) if objects is None else objects
        mean = np.asarray(mean, float)
        cov = np.asarray(covariance, float)
        n, K = mean.shape
        out = np.full((n, len(list(objects))), -np.inf)
        ok = np.all(np.isfinite(mean), axis=1) & np.all(np.isfinite(cov.reshape(n, -1)), axis=1)
        if not ok.any():
            return out
        for col, j in enumerate(objects):
            total = cov[ok] + np.diag(self.sigma[j] ** 2)[None]
            r = self.values[j][None] - mean[ok]
            chol = np.linalg.cholesky(total)
            z = np.linalg.solve(chol, r[..., None])[..., 0]
            logdet = 2.0 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
            out[ok, col] = -0.5 * (z ** 2).sum(axis=1) - 0.5 * (logdet + K * math.log(2 * math.pi))
        return out

    def log_likelihood_samples(self, samples, extra_cov=None) -> np.ndarray:
        """
        (S, n, J) log-likelihood of each object under each realisation s
        (its value as the prediction, Sigma_obs only): for EI/PI and Thompson
        sampling.
        """
        x = np.asarray(samples, float)                                   # (S, n, K)
        r = self.values[None, None] - x[:, :, None, :]                   # (S, n, J, K)
        s2 = self.sigma ** 2                                             # (J, K)
        out = -0.5 * ((r ** 2) / s2 + np.log(2 * math.pi * s2)).sum(axis=-1)
        return np.where(np.isfinite(out), out, -np.inf)

    def best_log_likelihood(self, truth) -> np.ndarray:
        """(J,) the incumbent f*: the best log-likelihood among simulated rows (true outputs, transformed)."""
        t = np.asarray(truth, float)
        ok = np.all(np.isfinite(t), axis=1)
        if not ok.any():
            return np.full(self.n_objects, -np.inf)
        ll = self.log_likelihood_samples(t[ok][None])[0]
        return ll.max(axis=0)


# Methodology [NR-35] (discussed): threshold mode: tolerances, reference distribution (prior default), tolerance
#   coverage, q = 95%. See docs/necessary_reading.md.
class Thresholds:
    """
    User tolerances (threshold mode).

    Parameters
    ----------
    tolerances : dict
        Output name -> tolerance t_l. Required for every regression output
        (there is no default value: a generic one would silently be too loose
        or too strict).
    outputs : OutputSet
    relative : bool or dict, optional
        Treat tolerances as fractions of the output's value (e.g. 0.01 = 1%).
        For a log-space output this is a constant in dex,
        log10(1 + t) (about t / ln 10 for small t); for a linear output it
        is t x |predicted value| at each point. Default False (absolute, in
        the transformed space).
    reference : "prior", array or callable, optional
        Where accuracy is required: "prior" (default) draws from the
        ParameterSet prior directly; an (n, n_inputs) array of points; or a
        callable (n, rng) -> (n, n_inputs) array (e.g. stars drawn from
        p(theta | phi) over plausible population parameters).
    tolerance_coverage : float, optional
        0.683 (default): compare the calibrated 1-sigma error with t.
        0.95: compare the calibrated 95% half-width (1.96 sigma_0.95).
    quantile : float, optional
        Fraction q of the reference distribution where the tolerance must
        hold. Default 0.95; up to 1 (not advised: a maximum is noisy).
    """

    def __init__(self, tolerances: dict, outputs, relative: Union[bool, dict] = False, reference="prior",
                 tolerance_coverage: float = ONE_SIGMA, quantile: float = DEFAULT_QUANTILE):
        self.names = tuple(outputs.regression_names)
        missing = [n for n in self.names if n not in tolerances]
        if missing:
            raise ValueError(f"Threshold mode needs a tolerance for every output; missing {missing}.")
        self.tolerances = np.array([float(tolerances[n]) for n in self.names])
        if np.any(~(self.tolerances > 0)):
            raise ValueError("Tolerances must be positive.")
        self.relative = np.array([relative.get(n, False) if isinstance(relative, dict) else bool(relative)
                                  for n in self.names])
        self.log_space = np.array([o.log_space for o in outputs.regression_outputs])
        if not 0 < quantile <= 1:
            raise ValueError("quantile must be in (0, 1].")
        if not 0 < tolerance_coverage < 1:
            raise ValueError("tolerance_coverage must be in (0, 1).")
        self.reference, self.quantile = reference, float(quantile)
        self.tolerance_coverage = float(tolerance_coverage)
        self.z = NormalDist().inv_cdf(0.5 + tolerance_coverage / 2)

    @property
    def coverage(self) -> Optional[float]:
        """The emulator calibration to use (None = the primary, 1-sigma)."""
        return None if abs(self.tolerance_coverage - ONE_SIGMA) < 1e-3 else self.tolerance_coverage

    def allowed(self, mean) -> np.ndarray:
        """
        (n, K) allowed std at points with predicted mean (n, K): t (absolute),
        log10(1 + t) (relative, log-space outputs) or t |mean| (relative,
        linear outputs), divided by z (1 for 1-sigma, 1.96 for 95%), so the
        comparison is always with the calibrated std of that coverage.
        """
        mean = np.asarray(mean, float)
        t = np.broadcast_to(self.tolerances, mean.shape).astype(float).copy()
        for k in np.flatnonzero(self.relative):
            t[:, k] = np.log10(1.0 + self.tolerances[k]) if self.log_space[k] else self.tolerances[k] * np.abs(mean[:, k])
        return t / self.z

    def draw_reference(self, n: int, inputs, rng=None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        if isinstance(self.reference, str):
            if self.reference != "prior":
                raise ValueError("reference must be 'prior', an array or a callable.")
            return prior_draws(inputs, n, rng)
        if callable(self.reference):
            return np.asarray(self.reference(n, rng))
        points = np.asarray(self.reference)
        if len(points) <= n:
            return points
        return points[rng.choice(len(points), n, replace=False)]


def prior_draws(inputs, n: int, rng=None, oversample: int = 20) -> np.ndarray:
    """
    Draws from a ParameterSet's prior: uniform unit-box points accepted with
    probability proportional to exp(log_prior) (rejection sampling; exact
    for bounded priors; uniform priors accept everything).
    """
    rng = np.random.default_rng(rng)
    out, total = [], 0
    for _ in range(100):
        u = rng.random((oversample * n, len(inputs)))
        x = inputs.from_unit(u)
        lp = np.asarray(inputs.log_prior(x), float)
        finite = np.isfinite(lp)
        if not finite.any():
            continue
        top = lp[finite].max()
        keep = finite & (np.log(rng.random(len(lp))) < lp - top)
        out.append(x[keep])
        total += int(keep.sum())
        if total >= n:
            break
    x = np.concatenate(out)[:n]
    if len(x) < n:
        raise RuntimeError("Could not draw enough points from the prior.")
    return x


# ======================================================================
# Stopping statistics
# ======================================================================

# Methodology [NR-28] (discussed): stopping statistic: q-quantile of sigma_em / sigma_allow, f = 0.1. See
#   docs/necessary_reading.md.
def regression_statistic(std, allowed, quantile: float = DEFAULT_QUANTILE, weights=None) -> np.ndarray:
    """
    Q_hat_q,l / target, per output: the q-quantile over the sample points of
    sigma_em,l / sigma_allow,l (1 = at target; every output must be <= 1).
    std, allowed : (n, K). Points without a prediction count as failing
    (infinite ratio). Optional weights give a weighted quantile.
    """
    ratio = np.asarray(std, float) / np.asarray(allowed, float)
    ratio = np.where(np.isfinite(ratio), ratio, np.inf)
    out = np.empty(ratio.shape[1])
    for k in range(ratio.shape[1]):
        out[k] = weighted_quantile(ratio[:, k], quantile, weights)
    return out


def weighted_quantile(x, q: float, weights=None) -> float:
    x = np.asarray(x, float)
    if x.size == 0:
        return float("nan")
    if weights is None:
        return float(np.quantile(x, q, method="higher") if np.isinf(x).any() else np.quantile(x, q))
    w = np.asarray(weights, float)
    order = np.argsort(x)
    c = np.cumsum(w[order]) / w.sum()
    return float(x[order][min(np.searchsorted(c, q), len(x) - 1)])


def quantile_standard_error(q: float, n_eff: float) -> float:
    """sqrt(q (1 - q) / N_eff): the uncertainty, in probability, of a q-quantile from N_eff draws."""
    return math.sqrt(q * (1 - q) / max(n_eff, 1.0))


# Methodology [NR-29] (discussed): Wilson score interval. See docs/necessary_reading.md.
def wilson_interval(successes: float, n: float, confidence: float = 0.95) -> tuple:
    """Wilson (1927) score interval for a proportion (n may be an effective count)."""
    if n <= 0:
        return (0.0, 1.0)
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def rule_of_three_runs(target: float = 0.99) -> int:
    """Test examples needed to confirm an error rate below 1 - target with no errors (3 / n; Hanley & Lippman-Hand 1983)."""
    return int(math.ceil(3.0 / (1.0 - target)))


# Methodology [NR-29] (discussed): per-class 99% recall and precision; effective count by run; rule of three. See
#   docs/necessary_reading.md.
def class_metrics(true, predicted, classes, run_ids=None, accepted=None, target: float = 0.99,
                  use_bound: bool = False) -> dict:
    """
    Per-class recall and precision on test rows, with Wilson lower bounds
    using an effective count of runs (rows of one run lie on one track and
    are correlated, so the count is the number of distinct test runs with
    rows of that class, not the rows). The classification test passes when,
    for every accepted class present, min(recall, precision) >= target (or,
    with use_bound, its lower bound >= target).

    Returns {"recall", "precision", "recall_bound", "precision_bound",
    "n_runs", "worst_error", "shortfall" (d_c = worst error / (1 - target)),
    "passed", "too_few_runs", "overall_accuracy"}.
    """
    true = np.asarray(true, int)
    predicted = np.asarray(predicted, int)
    run_ids = np.arange(true.size) if run_ids is None else np.asarray(run_ids, dtype=object)
    classes = list(classes)
    keep = range(len(classes)) if accepted is None else [classes.index(c) for c in accepted if c in classes]
    out = {"recall": {}, "precision": {}, "recall_bound": {}, "precision_bound": {}, "n_runs": {},
           "too_few_runs": [], "overall_accuracy": float(np.mean(true == predicted)) if true.size else float("nan")}
    worst = 0.0
    need = rule_of_three_runs(target)
    for k in keep:
        is_k, pred_k = true == k, predicted == k
        if not is_k.any():
            continue
        name = classes[k]
        hit = float(np.sum(is_k & pred_k))
        recall = hit / is_k.sum()
        precision = hit / pred_k.sum() if pred_k.any() else 0.0
        n_runs = len(set(run_ids[is_k].tolist()))
        n_pred_runs = max(len(set(run_ids[pred_k].tolist())), 1)
        out["recall"][name], out["precision"][name] = recall, precision
        out["recall_bound"][name] = wilson_interval(recall * n_runs, n_runs)[0]
        out["precision_bound"][name] = wilson_interval(precision * n_pred_runs, n_pred_runs)[0]
        out["n_runs"][name] = n_runs
        if n_runs < need:
            out["too_few_runs"].append(name)
        value = min(out["recall_bound"][name], out["precision_bound"][name]) if use_bound else min(recall, precision)
        worst = max(worst, 1.0 - value)
    out["worst_error"] = worst
    out["shortfall"] = worst / (1.0 - target)
    out["passed"] = bool(worst <= 1.0 - target + 1e-12) and bool(out["recall"])
    return out


def local_class_accuracy(probabilities, route, classes, accepted=None) -> dict:
    """
    E_k = mean over posterior (or reference) samples routed to class k of the
    calibrated probability of k: the expected accuracy where the posterior
    lies, per class.
    """
    p = np.asarray(probabilities, float)
    route = np.asarray(route, int)
    out = {}
    for k, name in enumerate(classes):
        if accepted is not None and name not in accepted:
            continue
        m = route == k
        if m.any():
            out[name] = float(np.nanmean(p[m, k]))
    return out


# Methodology [NR-28] (discussed): learning-curve forecast (report only). See docs/necessary_reading.md.
def learning_curve_forecast(n_runs: Sequence[float], statistic: Sequence[float], target: float = 1.0) -> dict:
    """
    Fit Q(N) = A N^-beta to the stopping statistic by least squares in log-log
    (learning-curve behaviour; Cortes et al. 1994, Hestness et al. 2017) and
    extrapolate the number of runs at which Q reaches the target. For
    guidance only: new regions or classes break the power law.
    """
    n = np.asarray(n_runs, float)
    q = np.asarray(statistic, float)
    ok = (n > 0) & np.isfinite(q) & (q > 0)
    if ok.sum() < 3:
        return {"A": None, "beta": None, "runs_needed": None}
    slope, intercept = np.polyfit(np.log(n[ok]), np.log(q[ok]), 1)
    beta = -slope
    if beta <= 0:
        return {"A": float(math.exp(intercept)), "beta": float(beta), "runs_needed": None}
    needed = math.exp((intercept - math.log(target)) / beta)
    return {"A": float(math.exp(intercept)), "beta": float(beta), "runs_needed": float(needed)}
