#!/usr/bin/env python3
"""
Pathwise posterior samples for Gaussian processes (Wilson et al. 2020,
"Efficiently sampling functions from Gaussian process posteriors").

Each realisation is one fixed function of the inputs, so realisations are
coherent: the same realisation is used at every point and in every call
(given the same seed), whatever the other points in the batch. That is what
ALC, greedy conditioning, Thompson sampling and the CMD emulator-error
options need. Independent normal draws at each point (the Regressor default)
are not coherent.

A realisation is the prior draw g plus a data-driven correction (Matheron's
rule):

    exact GP:  f(x) = g(x) + k(x, X) (K + s^2 I)^-1 (y - g(X) - e),   e ~ N(0, s^2 I)
    sparse GP: f(x) = mu0 + g(x) + k(x, Z) K_ZZ^-1 (u - g(Z)),         u ~ q(u)

with X, y the training data, s^2 the training noise (or jitter), Z the
inducing points and q(u) the variational distribution (u relative to the
prior mean mu0). The prior draw uses random Fourier features (Rahimi & Recht
2007): g(x) = sqrt(2 c / M) sum_m w_m cos(omega_m . x / l + b_m), with
w_m ~ N(0, 1), b_m ~ U(0, 2 pi) and omega_m from the kernel's spectral
density (multivariate Student-t with 2 nu degrees of freedom for a Matern
kernel, normal for the squared exponential). Only g is approximated, and its
error is suppressed near the data by the correction term; more features
(n_features) make it smaller everywhere.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_triangular

#: Rows evaluated at once (bounds memory: rows x features and rows x training points).
CHUNK = 4096


def matern(r, nu: float) -> np.ndarray:
    """Matern correlation at scaled distance r (squared exponential for nu = inf)."""
    if np.isinf(nu):
        return np.exp(-0.5 * r * r)
    if nu == 0.5:
        return np.exp(-r)
    if nu == 1.5:
        a = math.sqrt(3.0) * r
        return (1.0 + a) * np.exp(-a)
    if nu == 2.5:
        a = math.sqrt(5.0) * r
        return (1.0 + a + a * a / 3.0) * np.exp(-a)
    raise ValueError(f"Pathwise sampling supports nu = 0.5, 1.5, 2.5 or inf (got {nu}).")


def scaled_distance(A, B) -> np.ndarray:
    """Euclidean distances (n, m) between rows of A and B (already divided by the length scales)."""
    d2 = np.sum(A * A, axis=1)[:, None] + np.sum(B * B, axis=1)[None, :] - 2.0 * A @ B.T
    return np.sqrt(np.maximum(d2, 0.0))


def spectral_frequencies(rng, n_dim: int, nu: float, n_features: int) -> np.ndarray:
    """Frequencies (n_features, n_dim) drawn from the spectral density of a unit-length-scale kernel."""
    z = rng.standard_normal((n_features, n_dim))
    if np.isinf(nu):
        return z
    u = rng.chisquare(2.0 * nu, n_features)
    return z * np.sqrt(2.0 * nu / u)[:, None]


def prior_draws(Xs, omega, phase, weights, variance: float) -> np.ndarray:
    """Prior realisations (n, S) at scaled inputs Xs (n, d): random Fourier features times weights (M, S)."""
    M = omega.shape[0]
    return math.sqrt(2.0 * variance / M) * np.cos(Xs @ omega.T + phase) @ weights


def draw_parts(seed: int, output: int, n_dim: int, nu: float, n_features: int, n_samples: int):
    """The random pieces of one output's realisations (features, phases, weights) and a generator for the rest."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(output)]))
    omega = spectral_frequencies(rng, n_dim, nu, n_features)
    phase = rng.uniform(0.0, 2.0 * math.pi, n_features)
    weights = rng.standard_normal((n_features, n_samples))
    return omega, phase, weights, rng


def features(Xs, omega, phase, variance: float) -> np.ndarray:
    """Random Fourier feature matrix (n, M), scaled so that prior draws are features @ weights."""
    return math.sqrt(2.0 * variance / omega.shape[0]) * np.cos(Xs @ omega.T + phase)


def evaluate(X, parts, mean, std) -> np.ndarray:
    """
    Variance-corrected realisations (S, n) of one output at inputs X.

    parts: dict with omega, phase, weights (M, S), variance, lengthscale,
    nu, centres (scaled training or inducing inputs), coef (n_c, S) and
    mean_coef (n_c,) (the correction term and its expectation), offset (the
    prior mean), feature_solve (n_c, M) (the operator applied to the centre
    features in the correction), and either
      chol (n_c, n_c) and noise: exact GP, A = chol chol^T; the
        cross-covariances are first transformed to W^T = (chol^-1 k^T)^T, as
        scikit-learn computes its variance, and the noise draws contribute
        noise * |chol^-T W|^2; or
      inducing_matrix (n_c, n_c): sparse GP; the inducing-value draws
        contribute |k H|^2.
    No functions are stored, so a fitted model with cached parts can still be
    pickled. mean, std: (n,) the model's predictive mean and std.
    """
    X = np.asarray(X, float)
    out = np.empty((parts["weights"].shape[1], X.shape[0]))
    for start in range(0, X.shape[0], CHUNK):
        rows = slice(start, start + CHUNK)
        Xs = X[rows] / parts["lengthscale"]
        F = features(Xs, parts["omega"], parts["phase"], parts["variance"])
        k = parts["variance"] * matern(scaled_distance(Xs, parts["centres"]), parts["nu"])
        if parts.get("chol") is not None:
            k = solve_triangular(parts["chol"], k.T, lower=True).T
            noise_var = parts["noise"] * np.sum(solve_triangular(parts["chol"].T, k.T, lower=False) ** 2, axis=0)
        else:
            noise_var = np.sum((k @ parts["inducing_matrix"]) ** 2, axis=1)
        raw = F @ parts["weights"] + k @ parts["coef"]                       # (n, S), without the prior mean
        expected = k @ parts["mean_coef"]                                    # E over the draws
        d = F - k @ parts["feature_solve"]                                   # deviation per unit weight
        var_raw = np.sum(d * d, axis=1) + noise_var
        scale = np.divide(std[rows], np.sqrt(var_raw), out=np.zeros_like(var_raw), where=var_raw > 0)
        out[:, rows] = (mean[rows][:, None] + (raw - expected[:, None]) * scale[:, None]).T
    return out
