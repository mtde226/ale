"""
Building a query batch from scored candidates.

* condition: update the realisations as if a run at one point had been made,
  so later picks see the information the earlier picks will bring
  (greedy selection with conditioning; the "kriging believer" idea of
  Ginsbourger, Le Riche & Carraro 2010, here as an ensemble update).
* greedy_select: pick candidates one by one, recomputing scores after each
  pick.
* thompson_select: each slot takes a different realisation and its best
  candidate (Hernandez-Lobato et al. 2017).
* duplicate tolerance, track merging, failure penalty and cost-aware scores.

Methodology (discussed): greedy conditioned batches, Thompson sampling,
adaptive duplicate tolerance, merging candidates on the same track, failure
penalty, cost per unit (Snoek, Larochelle & Adams 2012). See "Necessary
reading".
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np


# ======================================================================
# Conditioning the realisations on a pick
# ======================================================================

# Methodology [NR-14] (discussed): ensemble square-root conditioning on a pick (greedy batches, ALC). See
#   docs/necessary_reading.md.
def condition(deviations, index: int, noise: float = 0.0) -> np.ndarray:
    """
    Update realisation deviations D (S, N, K) as if output values at point
    ``index`` had been observed (simulator noise variance ``noise``), one
    output at a time, with the serial square-root ensemble update (Whitaker &
    Hamill 2002, "ensemble square-root filter"):

        K_x   = Cov(x, c) / (Var(c) + n)
        D'_x  = D_x - beta K_x D_c,   beta = 1 / (1 + sqrt(n / (Var(c) + n)))

    which reduces every point's variance by exactly Cov(x, c)^2 / (Var(c) + n),
    the linear-Gaussian (GP-style) conditioning that ALC assumes. For n = 0,
    beta = 1. NaN deviations (points without a regressor) are left unchanged.
    """
    D = np.array(deviations, dtype=float)
    S = D.shape[0]
    for k in range(D.shape[2]):
        dc = D[:, index, k]
        if not np.all(np.isfinite(dc)):
            continue
        var_c = dc @ dc / max(S - 1, 1)
        if var_c + noise <= 0:
            continue
        cov = np.nan_to_num(D[:, :, k]).T @ dc / max(S - 1, 1)          # (N,)
        gain = cov / (var_c + noise)
        beta = 1.0 / (1.0 + np.sqrt(noise / (var_c + noise)))
        D[:, :, k] -= beta * dc[:, None] * gain[None, :]
    return D


# Methodology [NR-24] (discussed): approximate BALD conditioning (BatchBALD is the exact version). See
#   docs/necessary_reading.md.
def condition_probabilities(probability_samples, index: int) -> np.ndarray:
    """
    Approximate conditioning of class-probability realisations (S, N, C) on
    a pick, for greedy BALD batches: the same square-root update applied to
    the log-probabilities as if they were Gaussian, then renormalised. Exact
    joint BALD conditioning is BatchBALD (Kirsch, van Amersfoort & Gal 2019);
    this is the cheaper approximation agreed in the design.
    """
    P = np.clip(np.nan_to_num(np.asarray(probability_samples, float)), 1e-12, 1.0)
    logits = np.log(P)
    D = logits - logits.mean(axis=0, keepdims=True)
    D = condition(D, index)
    out = np.exp(logits.mean(axis=0, keepdims=True) + D)
    return out / out.sum(axis=2, keepdims=True)


# ======================================================================
# Duplicates, tracks, failures, cost
# ======================================================================

# Methodology [NR-25] (discussed): adaptive duplicate tolerance; merging of candidates on the same track. See
#   docs/necessary_reading.md.
def duplicate_tolerance(training_points, fraction: float = 0.1) -> float:
    """
    Adaptive duplicate tolerance: delta = fraction x the median
    nearest-neighbour distance among the training runs (in the encoded unit
    box of the simulator inputs), so it shrinks as the data get denser.
    """
    from scipy.spatial import cKDTree
    x = np.asarray(training_points, float)
    if len(x) < 2:
        return 0.0
    d, _ = cKDTree(x).query(x, k=2)
    return float(fraction * np.median(d[:, 1]))


class DuplicateFilter:
    """Rejects points within delta of any existing run or any point accepted so far (exact repeats always)."""

    def __init__(self, existing, delta: float):
        from scipy.spatial import cKDTree
        self.delta = float(delta)
        self.existing = np.asarray(existing, float)
        self.tree = cKDTree(self.existing) if len(self.existing) else None
        self.accepted = []

    def ok(self, point) -> bool:
        point = np.asarray(point, float)
        limit = max(self.delta, 1e-12)
        if self.tree is not None and self.tree.query(point)[0] <= limit:
            return False
        return not any(np.linalg.norm(point - a) <= limit for a in self.accepted)

    def add(self, point):
        self.accepted.append(np.asarray(point, float))


# Methodology [NR-26] (discussed): failure penalty (nearest-neighbour estimate; see the deviation note). See
#   docs/necessary_reading.md.
def failure_probability(candidates, runs, failed, k: int = 10) -> np.ndarray:
    """
    Probability that a run at each candidate fails, from its k nearest
    existing runs (in the encoded unit box of the simulator inputs):
    (failures among them + 0.5) / (k + 1), a smoothed nearest-neighbour
    estimate. Used as a soft penalty: score x (1 - p_fail).
    """
    from scipy.spatial import cKDTree
    runs = np.asarray(runs, float)
    failed = np.asarray(failed, bool)
    if len(runs) == 0 or not failed.any():
        return np.zeros(len(candidates))
    k = min(int(k), len(runs))
    _, idx = cKDTree(runs).query(np.asarray(candidates, float), k=k)
    idx = idx.reshape(len(candidates), -1)
    return (failed[idx].sum(axis=1) + 0.5) / (k + 1.0)


# Methodology [NR-27] (discussed): cost-aware acquisition, off by default. See docs/necessary_reading.md.
def cost_adjusted(scores, cost, gamma: float = 0.0) -> np.ndarray:
    """
    Cost-aware score a / c^gamma (Snoek, Larochelle & Adams 2012, "per
    second"): c is the predicted runtime, gamma in [0, 1] how strongly to
    penalise it (0 = off, the default).
    """
    if gamma == 0 or cost is None:
        return np.asarray(scores, float)
    return np.asarray(scores, float) / np.maximum(np.asarray(cost, float), 1e-12) ** float(gamma)


# ======================================================================
# Greedy selection
# ======================================================================

# Methodology [NR-24] (discussed): greedy selection with conditioning. See docs/necessary_reading.md.
def greedy_select(n: int, score_fn: Callable[[np.ndarray], np.ndarray], keys, accept: Callable,
                  on_pick: Optional[Callable] = None) -> list:
    """
    Pick up to n candidates one by one: scores = score_fn(remaining mask);
    the best remaining candidate whose key passes accept(key) is taken,
    on_pick(index) updates whatever the scores depend on (e.g. conditions
    the realisations), and the loop repeats. Candidates rejected by accept
    are dropped. Returns the chosen candidate indices in order.
    """
    keys = list(keys)
    remaining = np.ones(len(keys), dtype=bool)
    chosen = []
    while len(chosen) < n and remaining.any():
        scores = np.asarray(score_fn(remaining), float)
        scores = np.where(remaining & np.isfinite(scores), scores, -np.inf)
        order = np.argsort(-scores)
        picked = None
        for i in order:
            if not np.isfinite(scores[i]):
                break
            if accept(keys[i]):
                picked = int(i)
                break
            remaining[i] = False
        if picked is None:
            break
        chosen.append(picked)
        remaining[picked] = False
        if on_pick is not None:
            on_pick(picked)
    return chosen


# Methodology [NR-24] (discussed): Thompson sampling for batches. See docs/necessary_reading.md.
def thompson_select(n: int, objective_samples, keys, accept: Callable, rng=None) -> list:
    """
    Thompson sampling for a batch: slot j takes realisation s_j (all
    different while there are enough) and the remaining candidate that is
    best under that realisation's objective (S, n_candidates), e.g. the
    log-likelihood of the observations. The realisations' differences spread
    the batch without extra cost.
    """
    rng = np.random.default_rng(rng)
    obj = np.asarray(objective_samples, float)
    S = obj.shape[0]
    order = rng.permutation(S)
    keys = list(keys)
    used = np.zeros(obj.shape[1], dtype=bool)
    chosen = []
    j = 0
    while len(chosen) < n and not used.all() and j < 4 * max(S, n):
        row = np.where(used | ~np.isfinite(obj[order[j % S]]), -np.inf, obj[order[j % S]])
        j += 1
        for i in np.argsort(-row):
            if not np.isfinite(row[i]):
                break
            if accept(keys[i]):
                chosen.append(int(i))
                used[i] = True
                break
            used[i] = True
    return chosen


# ======================================================================
# Failure classifier (run level)
# ======================================================================

#: Run outcomes recorded by active learning.
OUTCOMES = ("success", "fixed_by_retry", "no_convergence", "nonphysical")
#: Outcomes that count as bad for the failure model (fixable failures do not).
BAD_OUTCOMES = ("no_convergence", "nonphysical")


# Methodology [NR-26] (discussed): a run-level failure classifier over the simulator inputs, from termination
#   categories, with the nearest-neighbour estimate as the fallback. See docs/necessary_reading.md.
class FailureModel:
    """
    Probability that a run at given simulator inputs ends badly: a
    persistent failure to converge or a non-physical stop. Trained on every
    run's outcome (success, fixed by a jittered retry, persistent
    no-convergence, non-physical stop) at its simulator inputs (encoded unit
    box, no age); fixable failures count as good.

    A random-forest classifier with balanced class weights (failures are
    usually rare) once there are at least ``min_bad`` bad and ``min_good``
    good runs; before that the nearest-neighbour estimate
    (failure_probability). A random 20% of runs (at least 5) is held out to
    report the model's accuracy and Brier score (mean squared error of the
    predicted probabilities) before it is refitted on all runs.

    Bad outcomes are kept separate (multi-class), so the report gives each
    one's probability; the penalty uses their sum.
    """

    def __init__(self, kind: str = "auto", min_bad: int = 20, min_good: int = 20, random_state=None):
        if kind not in ("auto", "knn", "classifier"):
            raise ValueError("failure_model must be 'auto', 'knn' or 'classifier'.")
        self.kind, self.min_bad, self.min_good = kind, int(min_bad), int(min_good)
        self.random_state = random_state
        self.model, self.report = None, {"model": "none"}
        self.units, self.labels = np.zeros((0, 0)), np.array([], dtype=object)

    def fit(self, units, outcomes) -> "FailureModel":
        units = np.asarray(units, float)
        outcomes = np.asarray(outcomes, dtype=object)
        self.units = units
        self.labels = np.where(np.isin(outcomes, BAD_OUTCOMES), outcomes, "good")
        n_bad = int(np.isin(self.labels, BAD_OUTCOMES).sum())
        n_good = int((self.labels == "good").sum())
        self.model = None
        self.report = {"model": "knn" if n_bad else "none", "n_bad": n_bad, "n_good": n_good,
                       "counts": {str(k): int(v) for k, v in zip(*np.unique(outcomes.astype(str), return_counts=True))}
                       if outcomes.size else {}}
        use_classifier = self.kind == "classifier" or (self.kind == "auto" and n_bad >= self.min_bad and
                                                       n_good >= self.min_good)
        if not use_classifier or n_bad == 0 or n_good == 0:
            return self
        from sklearn.ensemble import RandomForestClassifier
        rng = np.random.default_rng(self.random_state)
        make = lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced", min_samples_leaf=2,  # noqa
                                              random_state=None if self.random_state is None
                                              else int(self.random_state) % (2 ** 31))
        n = len(units)
        hold = rng.permutation(n)[:max(5, n // 5)]
        train = np.setdiff1d(np.arange(n), hold)
        if len(np.unique(self.labels[train])) > 1:
            check = make().fit(units[train], self.labels[train])
            p_bad = 1.0 - check.predict_proba(units[hold])[:, list(check.classes_).index("good")] \
                if "good" in check.classes_ else np.ones(len(hold))
            is_bad = (self.labels[hold] != "good").astype(float)
            self.report["held_out"] = {"n": int(len(hold)), "brier": float(np.mean((p_bad - is_bad) ** 2)),
                                       "accuracy": float(np.mean((p_bad > 0.5) == (is_bad > 0.5)))}
        self.model = make().fit(units, self.labels)
        self.report["model"] = "classifier"
        return self

    def probability(self, candidates, by_outcome: bool = False):
        """P(bad) per candidate (and, with by_outcome, a dict of each bad outcome's probability)."""
        candidates = np.asarray(candidates, float)
        if self.model is None:
            bad = np.isin(self.labels, BAD_OUTCOMES)
            p = failure_probability(candidates, self.units, bad) if bad.any() else np.zeros(len(candidates))
            return (p, {}) if by_outcome else p
        proba = self.model.predict_proba(candidates)
        classes = list(self.model.classes_)
        p_good = proba[:, classes.index("good")] if "good" in classes else np.zeros(len(candidates))
        p = 1.0 - p_good
        if by_outcome:
            return p, {c: proba[:, i] for i, c in enumerate(classes) if c != "good"}
        return p
