"""
Acquisition scores for active learning, and how they are combined.

Every score is computed from an EnsembleView (see view.py): S coherent
realisations of the emulator at a set of points, each realisation one fixed
network (or tree) applied to every point, so covariances between points are
meaningful. All regression quantities are in the emulator's transformed
space (physical units, or log10 "dex" for log-space outputs).

Normalisation by stopping target
--------------------------------
Each score is divided by its value "at target", so a normalised score of 1
means exactly at target, above 1 means work remains:

* regression: sigma_allow,l is the largest acceptable calibrated std of output
  l (f * sigma_obs,l in observation mode, the tolerance t_l in threshold
  mode); variance-type scores are divided by sigma_allow^2, the std ratio by
  sigma_allow.
* classification: the score of a point whose top class has probability 0.99
  (the 99% classification target).

Methodology (discussed): normalisation by stopping target, power mean over
outputs, adaptive output weights, the four combiners and the adaptive split
fraction alpha. See "Necessary reading": ALC, ALM, BALD, margin sampling,
power mean / L_p scalarisation, A-optimality.
"""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np

#: Regression heuristics. "alc" is the default.
REGRESSION_HEURISTICS = ("alc", "alm", "sigma", "ei", "pi")
#: Classification heuristics. "bald" is the default.
CLASSIFICATION_HEURISTICS = ("bald", "least_confidence", "margin", "entropy", "softmax")
#: Ways of combining classification and regression. "split" is the default.
COMBINERS = ("split", "product", "sum", "mixture")
#: Classification target: the probability of the top class at target.
CLASS_TARGET = 0.99
#: Floor that keeps logs finite in the product combiner.
SCORE_FLOOR = 1e-12


# ======================================================================
# Combining outputs: weighted power mean
# ======================================================================

def check_power(p) -> Union[str, float]:
    """
    Validate the power-mean order: "sum" (A-optimal, p = 1), "max" (limit
    p -> infinity) or a real number >= 1. Orders below 1 would favour the
    better outputs (p -> 0 is the geometric mean, an AND over outputs; p < 0
    tends to the minimum), so they are rejected.
    """
    if isinstance(p, str):
        if p not in ("sum", "max"):
            raise ValueError(f"p must be 'sum', 'max' or a number >= 1 (got {p!r}).")
        return p
    p = float(p)
    if not math.isfinite(p) or p < 1:
        raise ValueError(f"p must be 'sum', 'max' or a number >= 1 (got {p}).")
    return p


# Methodology [NR-18] (discussed): weighted power mean over outputs; 'sum' (A-optimal), 'max', real p >= 1. See
#   docs/necessary_reading.md.
def power_mean(x, weights=None, p: Union[str, float] = 4.0, axis: int = -1) -> np.ndarray:
    """
    Weighted power mean along ``axis``:

        M_p(x; w) = ( sum_l w_l x_l^p / sum_l w_l )^(1/p)

    x_l >= 0 are the per-output normalised scores, w_l >= 0 the output
    weights, p the order (Hardy, Littlewood & Polya 1934). p = 1 ("sum") is
    the weighted mean (the A-optimal / trace criterion); as p -> infinity
    ("max") it tends to the maximum over outputs with w_l > 0, where the
    weights' sizes drop out (weighted Chebyshev is deliberately not used, so
    that 1 keeps meaning "at target"). Computed as x_max * M_p(x / x_max) to
    avoid overflow at large p. NaN entries are ignored.
    """
    p = check_power(p)
    x = np.asarray(x, dtype=float)
    x = np.moveaxis(x, axis, -1)
    w = np.ones(x.shape[-1]) if weights is None else np.asarray(weights, dtype=float)
    w = np.broadcast_to(w, x.shape).copy()
    w[~np.isfinite(x)] = 0.0
    x = np.where(np.isfinite(x), np.maximum(x, 0.0), 0.0)
    total = w.sum(axis=-1)
    if p == "max":
        out = np.where(w > 0, x, -np.inf).max(axis=-1)
        return np.where(total > 0, out, np.nan)
    order = 1.0 if p == "sum" else p
    top = np.where(w > 0, x, 0.0).max(axis=-1)
    safe = np.where(top > 0, top, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        inner = (w * (x / safe[..., None]) ** order).sum(axis=-1) / total
        out = safe * inner ** (1.0 / order)
    out = np.where(top > 0, out, 0.0)
    return np.where(total > 0, out, np.nan)


# Methodology [NR-19] (discussed): adaptive output weights from each output's distance to target. See
#   docs/necessary_reading.md.
def adaptive_output_weights(shortfall, user_weights=None, cap: float = 10.0) -> np.ndarray:
    """
    Output weights from how far each output is from passing:

        w_l = u_l * min(Q_l, cap)

    where Q_l = Q_hat_q,l / f_l (observation mode) or Q_hat_q,l / t_l
    (threshold mode) is the previous round's normalised stopping statistic
    (1 = at target), u_l the optional user weight (default 1) and cap the
    largest weight. Outputs already passing fade without being dropped.
    Before any statistic exists (shortfall None), the user weights are used.
    """
    if shortfall is None:
        return np.ones(0) if user_weights is None else np.asarray(user_weights, float)
    q = np.asarray(shortfall, dtype=float)
    u = np.ones_like(q) if user_weights is None else np.asarray(user_weights, dtype=float)
    q = np.where(np.isfinite(q), q, cap)
    return u * np.minimum(np.maximum(q, 0.0), cap)


# ======================================================================
# Regression heuristics (per output, normalised)
# ======================================================================

# Methodology [NR-14] (discussed): ALM. See docs/necessary_reading.md.
def alm_scores(view, allow) -> np.ndarray:
    """
    ALM (MacKay 1992): the predictive variance at the candidate itself,
    normalised: sigma_l^2(theta) / sigma_allow,l^2. Shape (n, K).
    """
    return view.std ** 2 / np.asarray(allow, float) ** 2


def sigma_scores(view, allow) -> np.ndarray:
    """
    The std ratio sigma_l(theta) / sigma_allow,l (the original "Sigma"
    heuristic done properly: calibrated std, in the transformed space, over
    the allowed std, which in observation mode is f * sigma_obs). Shape (n, K).
    """
    return view.std / np.asarray(allow, float)


# Methodology [NR-14] (discussed): ALC from the ensemble covariance (default regression heuristic). See
#   docs/necessary_reading.md.
def alc_scores(deviations, candidates, references, ref_allow, ref_weights=None, noise: float = 0.0) -> np.ndarray:
    """
    ALC (Cohn, Ghahramani & Jordan 1996), per output, normalised:

        a_l(c) = (1/W) sum_m w_m Cov_s[f_l(theta_m), f_l(c)]^2
                 / (Var_s[f_l(c)] + sigma_n^2) / sigma_allow,l(m)^2

    deviations : (S, N, K) array
        Realisations minus their mean over s, at all points (candidates and
        references) from one joint, coherent evaluation.
    candidates, references : index arrays into the N points.
    ref_allow : (M, K) allowed std at each reference point.
    ref_weights : (M,) weights w_m (default 1), W = sum_m w_m.
    noise : simulator noise variance sigma_n^2 in the transformed space
        (about 0 for MESA).

    The covariance across realisations stands in for the GP kernel: the
    ensemble-Kalman (linear-Gaussian) approximation of the variance a run at
    c would remove at theta_m. Reliable as a ranking, not as a forecast of
    the error after retraining (see Leclercq 2018, ExpIntVar, for the same
    conditioning step with posterior weighting). NaN realisations (no
    regressor) count as zero deviation. Returns (n_candidates, K).
    """
    D = np.nan_to_num(np.asarray(deviations, float))
    S = D.shape[0]
    Dc, Dm = D[:, candidates], D[:, references]                    # (S, Nc, K), (S, M, K)
    var_c = (Dc ** 2).sum(axis=0) / max(S - 1, 1) + noise          # (Nc, K)
    w = np.ones(Dm.shape[1]) if ref_weights is None else np.asarray(ref_weights, float)
    inv_allow2 = 1.0 / np.asarray(ref_allow, float) ** 2             # (M, K)
    out = np.zeros(var_c.shape)
    for k in range(D.shape[2]):
        cov = Dm[:, :, k].T @ Dc[:, :, k] / max(S - 1, 1)           # (M, Nc)
        out[:, k] = ((w * inv_allow2[:, k])[:, None] * cov ** 2).sum(axis=0) / w.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(var_c > 0, out / var_c, 0.0)
    return out


# Methodology [NR-15] (discussed): EI / PI on the log-likelihood with incumbent = best simulated run. See
#   docs/necessary_reading.md.
def improvement_scores(log_like_samples, incumbent: float, xi: float = 0.0, kind: str = "ei") -> np.ndarray:
    """
    Expected improvement or probability of improvement of the log-likelihood
    (Jones, Schonlau & Welch 1998; Brochu, Cora & de Freitas 2010; Leclercq
    2018), computed directly from the realisations instead of the Gaussian
    closed form (the log-likelihood under the emulator is not Gaussian):

        EI(theta) = E_s[ max(0, log L_s(theta) - f* - xi) ]
        PI(theta) = P_s( log L_s(theta) > f* + xi )

    log_like_samples : (S, n) log-likelihood of the observations under each
        realisation s at each candidate.
    incumbent : f*, the best log-likelihood among the runs already simulated
        (from their true outputs), as in Leclercq (2018), not the network's
        own prediction at theta.
    xi : exploration margin (the original xi_ei).
    """
    L = np.asarray(log_like_samples, float)
    gain = L - incumbent - xi
    if kind == "ei":
        return np.nanmean(np.maximum(gain, 0.0), axis=0)
    if kind == "pi":
        return np.nanmean(gain > 0, axis=0)
    raise ValueError(f"kind must be 'ei' or 'pi' (got {kind!r}).")


# ======================================================================
# Classification heuristics
# ======================================================================

def _entropy(p, axis=-1):
    p = np.clip(np.asarray(p, float), 1e-300, 1.0)
    return -(p * np.log(p)).sum(axis=axis)


# Methodology [NR-16] (discussed): BALD default; least confidence, margin, entropy; softmax kept; new_class dropped.
#   See docs/necessary_reading.md.
def classification_scores(heuristic: str, probabilities, probability_samples=None) -> np.ndarray:
    """
    Raw classification scores, shape (n,), from calibrated probabilities
    (n, C) and, for BALD, probability samples (S, n, C):

    * "bald" (Houlsby et al. 2011): I = H[p_bar] - (1/S) sum_s H[p_s], the
      mutual information between the class and the model (reducible
      uncertainty). Falls back to the entropy when there are no samples.
    * "least_confidence": 1 - max_k p_k.
    * "margin" (Scheffer et al. 2001): 1 - (p_1 - p_2), the two largest.
    * "entropy": H[p] = -sum_k p_k ln p_k.
    * "softmax": kept from the original code as is: 1 - max_k softmax(p)_k,
      a softmax applied to probabilities. Note that it compresses the score
      range (two classes: [0.27, 0.5] instead of [0, 0.5]); it is kept only
      for comparison with earlier runs.
    """
    p = np.asarray(probabilities, float)
    if heuristic == "bald":
        if probability_samples is None:
            return _entropy(p)
        s = np.asarray(probability_samples, float)
        return np.maximum(_entropy(s.mean(axis=0)) - _entropy(s).mean(axis=0), 0.0)
    if heuristic == "least_confidence":
        return 1.0 - p.max(axis=1)
    if heuristic == "margin":
        if p.shape[1] < 2:
            return np.zeros(p.shape[0])
        top = np.sort(p, axis=1)
        return 1.0 - (top[:, -1] - top[:, -2])
    if heuristic == "entropy":
        return _entropy(p)
    if heuristic == "softmax":
        e = np.exp(p)
        return 1.0 - (e / e.sum(axis=1, keepdims=True)).max(axis=1)
    raise ValueError(f"Unknown classification heuristic {heuristic!r}; choose from {CLASSIFICATION_HEURISTICS}.")


def binary_entropy(x: float) -> float:
    """H_b(x) = -x ln x - (1 - x) ln(1 - x), in nats."""
    return 0.0 if x in (0.0, 1.0) else -x * math.log(x) - (1 - x) * math.log(1 - x)


# Methodology [NR-17] (discussed): tau_c at 99%: the entropy bound H_b(e) + e ln(K-1) (Fano's inequality). See
#   docs/necessary_reading.md.
def classification_target(heuristic: str, n_classes: int, target: float = CLASS_TARGET) -> float:
    """
    tau_c: the score of a point at the classification target (top-class
    probability ``target``, default 0.99), used to normalise the score.

    * least_confidence: 1 - target (0.01).
    * margin: 1 - (target - (1 - target)) = 2 (1 - target) (0.02).
    * entropy and bald: H_b(1 - target) + (1 - target) ln(K - 1), the largest
      entropy a point can have with its top class at ``target`` (the rest
      spread evenly). BALD never exceeds the entropy of the mean
      probabilities, so a normalised BALD above 1 guarantees the point is
      below the target; below 1 does not guarantee it is above (the stopping
      decision uses the accuracy tests, not this bound).
    * softmax: its score at probabilities (target, 1 - target, 0, ...).
    """
    e = 1.0 - target
    K = max(int(n_classes), 2)
    if heuristic == "least_confidence":
        return e
    if heuristic == "margin":
        return 2.0 * e
    if heuristic in ("entropy", "bald"):
        return binary_entropy(e) + e * math.log(K - 1)
    if heuristic == "softmax":
        p = np.zeros((1, K))
        p[0, 0], p[0, 1] = target, e
        return float(classification_scores("softmax", p)[0])
    raise ValueError(f"Unknown classification heuristic {heuristic!r}.")


# ======================================================================
# Combining classification and regression
# ======================================================================

# Methodology [NR-20] (discussed): combiners: product (original), sum (target-normalised). See
#   docs/necessary_reading.md.
def combine_scores(combiner: str, class_score, regression_score, priority: float = 2.0,
                   weights=(1.0, 1.0), exponents=(1.0, 1.0)) -> np.ndarray:
    """
    One score per point from normalised classification and regression
    scores (for "product", "sum"; "split" works at batch level and "mixture"
    builds its own score from mixture realisations, so neither comes here).

    * "product" (the original design): log a = s_c log a_c + s_r log a_r with
      s_c = priority * exponents[0], s_r = exponents[1]. Needs no
      normalisation (constant factors only shift log a); an AND over the two
      goals, kept mainly for comparison. A small floor keeps logs finite.
      Returns log a.
    * "sum": w_c a_c + w_r a_r on target-normalised scores, with
      w_c = priority * weights[0], w_r = weights[1] (an OR).

    Either score may be None (no classifier, or no regressors yet); the other
    is then used alone. Missing values (NaN) count as 0.
    """
    c = None if class_score is None else np.nan_to_num(np.asarray(class_score, float))
    r = None if regression_score is None else np.nan_to_num(np.asarray(regression_score, float))
    if combiner == "product":
        terms = []
        if c is not None:
            terms.append(priority * exponents[0] * np.log(np.maximum(c, SCORE_FLOOR)))
        if r is not None:
            terms.append(exponents[1] * np.log(np.maximum(r, SCORE_FLOOR)))
        return sum(terms)
    if combiner == "sum":
        out = 0.0
        if c is not None:
            out = out + priority * weights[0] * c
        if r is not None:
            out = out + weights[1] * r
        return np.asarray(out, float)
    raise ValueError(f"combine_scores handles 'product' and 'sum' (got {combiner!r}).")


# Methodology [NR-20] (discussed): adaptive split alpha with classification priority lambda_c = 2, floor 0.2, cap 0.9.
#   See docs/necessary_reading.md.
def split_fraction(class_shortfall: Optional[float], regression_shortfall: Optional[float],
                   priority: float = 2.0, floor: float = 0.2, cap: float = 0.9,
                   fixed: Optional[float] = None, regressors_ready: bool = True) -> float:
    """
    alpha, the share of a query batch chosen by the classification criterion
    in the "split" combiner:

        alpha = clip( lambda_c d_c / (lambda_c d_c + d_r), floor, cap )

    d_c = max_k e_k / 0.01 with e_k = 1 - min(recall_k, precision_k) (the worst
    class's error rate over the allowed 1%), d_r = max_l Q_hat_q,l / f_l (or
    / t_l), both 1 at target; lambda_c = ``priority`` >= 1 gives a weak
    classifier priority (its runs also give the regressors data near the
    boundaries). Before the regressor gate passes, alpha = 1; a ``fixed``
    alpha overrides all of this. Without a classifier, alpha = 0.
    """
    if class_shortfall is None:
        return 0.0
    if fixed is not None:
        return float(fixed)
    if not regressors_ready or regression_shortfall is None:
        return 1.0
    dc, dr = max(float(class_shortfall), 0.0), max(float(regression_shortfall), 0.0)
    if dc + dr == 0:
        return float(floor)
    alpha = priority * dc / (priority * dc + dr)
    return float(np.clip(alpha, floor, cap))
