"""
EnsembleView: what active learning needs from the emulator at a set of points,
from one joint, coherent evaluation.

Coherent means each realisation s is one fixed member of the emulator (one
ensemble member with one shared dropout mask, or one tree) applied to every
point, so the covariance across realisations between two points is
meaningful (it is zero for independently masked rows). The points of one
view (candidates and references together) are evaluated with the same seed,
which gives the same masks for every row.

Routing is hard during active learning (agreed design): each point uses the
regressor of its most probable class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class EnsembleView:
    """
    Fields (n points, S realisations, K regression outputs, C classes):

    samples : (S, n, K) realisations in the transformed space (calibrated),
        NaN where the point's class has no regressor.
    mean, std : (n, K) predictive mean and calibrated std (transformed space).
    covariance : (n, K, K) or None, the calibrated emulator covariance D R D.
    probabilities : (n, C) calibrated class probabilities, or None without a
        classifier.
    probability_samples : (S_c, n, C) or None, class-probability realisations
        (for BALD and the mixture combiner).
    route : (n,) predicted class index (-1 without a classifier).
    has_regressor : (n,) bool.
    combination : (n,) combination index, -1 where there is no component.
    expert_samples : (S, n, C, K) or None, every class's expert realisations
        at every point (only with experts=True; for the mixture combiner).
    """

    samples: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    covariance: Optional[np.ndarray]
    probabilities: Optional[np.ndarray]
    probability_samples: Optional[np.ndarray]
    route: np.ndarray
    has_regressor: np.ndarray
    combination: np.ndarray
    expert_samples: Optional[np.ndarray] = None

    @property
    def deviations(self) -> np.ndarray:
        """Realisations minus their mean over realisations, (S, n, K)."""
        return self.samples - np.nanmean(self.samples, axis=0, keepdims=True)

    def take(self, index) -> "EnsembleView":
        """A view of a subset of the points."""
        index = np.asarray(index)
        pick = lambda a, axis=0: None if a is None else np.take(a, index, axis=axis)  # noqa: E731
        return EnsembleView(pick(self.samples, 1), pick(self.mean), pick(self.std), pick(self.covariance),
                            pick(self.probabilities), pick(self.probability_samples, 1), pick(self.route),
                            pick(self.has_regressor), pick(self.combination), pick(self.expert_samples, 1))


def _classes_of(emulator) -> int:
    return emulator.outputs.class_output.num_classes if emulator.outputs.class_output else 0


# Methodology [NR-08] (discussed): hard routing during active learning; coherent realisations. See
#   docs/necessary_reading.md.
def ensemble_view(emulator, values, n_samples: int = 600, seed: int = 0, class_samples: bool = True,
                  coverage: Optional[float] = None, covariance: bool = False, experts: bool = False) -> EnsembleView:
    """
    Evaluate the emulator at ``values`` (an (n, n_inputs) array or a table)
    for active learning: S = n_samples coherent realisations per point (fewer
    for algorithms with a fixed number of natural samples), calibrated means
    and stds, class probabilities and, with class_samples, class-probability
    realisations. ``coverage`` selects the calibration (default the first,
    0.683).
    """
    X_values, combo_index, _ = emulator._points(values)
    n, K, C = len(combo_index), len(emulator.outputs.regression_outputs), _classes_of(emulator)
    samples = None
    mean, std = np.full((n, K), np.nan), np.full((n, K), np.nan)
    cov = np.full((n, K, K), np.nan) if covariance else None
    probs = np.full((n, C), np.nan) if C else None
    psamples = None
    route = np.full(n, -1, dtype=int)
    has_regressor = np.zeros(n, dtype=bool)
    expert = None
    for c, component in emulator.components.items():
        rows = np.flatnonzero(combo_index == c)
        if rows.size == 0:
            continue
        X = component._encode(X_values[rows])
        r = None
        if component.has_classifier and component.classifier_fitted:
            p = component._probabilities(X)
            probs[rows] = p
            r = np.argmax(p, axis=1)
            route[rows] = r
            if class_samples:
                ps = component.classifier.predict_proba_samples(X, n_samples, seed)
                if ps is not None:
                    adjust = component.class_calibration
                    ps = ps if adjust is None else adjust.apply(ps)
                    if psamples is None:
                        psamples = np.full((ps.shape[0], n, C), np.nan)
                    m = min(ps.shape[0], psamples.shape[0])
                    psamples[:m, rows] = ps[:m]
        if not component.regressors_fitted:
            continue
        for key, sub in component._groups(r, rows.size):
            rset = component.regressor_sets[key]
            Xs = X[sub]
            m_t, s_t = component._transformed(key, Xs, coverage)
            mean[rows[sub]], std[rows[sub]] = m_t, s_t
            if covariance:
                matrix = np.eye(K) if rset.correlation is None else rset.correlation.matrix
                cov[rows[sub]] = s_t[:, :, None] * matrix * s_t[:, None, :]
            z = rset.regressor.predict_samples(Xs, n_samples, seed)
            calibration = component._pick_calibration(rset, coverage)
            if calibration is not None:
                centre = rset.regressor.predict(Xs)
                z = centre + (z - centre) * calibration.factors
            t = z * [sc.scale for sc in rset.scalings] + [sc.offset for sc in rset.scalings]
            if samples is None:
                samples = np.full((t.shape[0], n, K), np.nan)
            m = min(t.shape[0], samples.shape[0])
            samples[:m, rows[sub]] = t[:m]
            has_regressor[rows[sub]] = True
        if experts and C and component.has_classifier:
            for k, key in component.covered.items():
                rset = component.regressor_sets[key]
                z = rset.regressor.predict_samples(X, n_samples, seed)
                calibration = component._pick_calibration(rset, coverage)
                if calibration is not None:
                    centre = rset.regressor.predict(X)
                    z = centre + (z - centre) * calibration.factors
                t = z * [sc.scale for sc in rset.scalings] + [sc.offset for sc in rset.scalings]
                if expert is None:
                    expert = np.full((t.shape[0], n, C, K), np.nan)
                m = min(t.shape[0], expert.shape[0])
                expert[:m, rows, k] = t[:m]
    if samples is None:
        samples = np.full((1, n, K), np.nan)
    return EnsembleView(samples, mean, std, cov, probs, psamples, route, has_regressor, combo_index, expert)


# Methodology [NR-20] (discussed): mixture combiner: realisations of the class-marginalised prediction. See
#   docs/necessary_reading.md.
def mixture_samples(view: EnsembleView, rng=0) -> Optional[np.ndarray]:
    """
    Realisations of the class-marginalised prediction, for the "mixture"
    combiner: in realisation s, each point takes a class drawn from that
    realisation's own class probabilities p_s, and that class's expert value
    in realisation s. Their spread therefore contains both the experts' own
    variance (within-class) and their disagreement weighted by the class
    uncertainty (between-class):

        Var_mix,l = sum_k p_k sigma_k,l^2 + sum_k p_k (mu_k,l - mu_bar_l)^2.

    Needs a view built with experts=True and class-probability realisations;
    returns (S, n, K), or None if either is missing. A drawn class without an
    expert gives NaN (no information).
    """
    if view.probability_samples is None or view.expert_samples is None:
        return None
    rng = np.random.default_rng(rng)
    E = view.expert_samples
    S, n = E.shape[0], E.shape[1]
    ps = view.probability_samples
    out = np.full((S, n, E.shape[3]), np.nan)
    for s in range(S):
        p = np.nan_to_num(ps[s % ps.shape[0]])
        cumulative = np.cumsum(p, axis=1)
        cumulative[:, -1] = np.maximum(cumulative[:, -1], 1.0)
        # one uniform per realisation, shared by every point, so the class draws are coherent too
        drawn = (rng.random() > cumulative).sum(axis=1)
        drawn = np.minimum(drawn, E.shape[2] - 1)
        out[s] = E[s, np.arange(n), drawn]
    return out
