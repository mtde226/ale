#!/usr/bin/env python3
"""
Random forests, exact Gaussian processes, gradient-boosted trees and RBF
interpolation (scikit-learn and SciPy), as regressors and, where they apply,
classifiers.

Each regressor fits one model per output (missing targets are dropped for
that output only). Models are saved with joblib, which, like pickle, can run
code when loading: only load files you trust.
"""

from __future__ import annotations

import math
import os
import warnings
from typing import Optional

import joblib
import numpy as np

from . import pathwise
from .base import Classifier, EmulatorWarning, Regressor, register_algorithm


def _warn(message: str):
    warnings.warn(message, EmulatorWarning, stacklevel=3)


def _fit_quietly(model, X, y, what: str):
    """
    Fit a scikit-learn GP, replacing its many optimiser warnings with one
    short EmulatorWarning. Hitting a length-scale bound is often correct (an
    input the output does not depend on gets an ever longer length scale).
    """
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        _warn(f"{what}: the hyperparameter fit stopped early or reached a bound. Often harmless (e.g. an input "
              "the output does not depend on); check validation accuracy.")
    return model


class _PerOutputMixin:
    """Fit one scikit-learn-style model per output column, skipping missing targets."""

    def _fit_per_output(self, X, Y, make_model):
        self.models = []
        for k in range(Y.shape[1]):
            ok = ~np.isnan(Y[:, k])
            model = make_model(k)
            model.fit(X[ok], Y[ok, k])
            self.models.append(model)

    def _save_state(self, directory):
        joblib.dump(self.models, os.path.join(directory, "models.joblib"), compress=3)

    def _load_state(self, directory, info):
        self._restore_shape(info)
        self.models = joblib.load(os.path.join(directory, "models.joblib"))


# ======================================================================
# Random forest
# ======================================================================

@register_algorithm("regressor", "random_forest")
class RandomForestRegressor(_PerOutputMixin, Regressor):
    """
    Random forest per output (scikit-learn). Its uncertainty is the spread of
    the individual trees' predictions.

    Warning raised on construction: tree spread is only a rough epistemic
    estimate, and predictions are piecewise constant and flat outside the
    training data.

    Parameters
    ----------
    n_estimators : int
        Trees per forest. Default 200.
    min_samples_leaf : int
        Default 1.
    max_features : float or str
        Share (or rule) of inputs considered at each split. Default 1.0.
    n_jobs : int
        Parallel jobs for fitting and prediction. Default -1 (all cores).
    """

    def __init__(self, n_estimators: int = 200, min_samples_leaf: int = 1, max_features=1.0, n_jobs: int = -1,
                 random_state: Optional[int] = None):
        super().__init__(random_state)
        self.n_estimators, self.min_samples_leaf = int(n_estimators), int(min_samples_leaf)
        self.max_features, self.n_jobs = max_features, int(n_jobs)
        _warn("Random forest uncertainty (the spread of its trees) is only a rough epistemic estimate, and its "
              "predictions are piecewise constant and flat outside the training data.")

    def get_options(self):
        return {"n_estimators": self.n_estimators, "min_samples_leaf": self.min_samples_leaf,
                "max_features": self.max_features, "n_jobs": self.n_jobs, "random_state": self.random_state}

    def _fit(self, X, Y, X_val, Y_val, groups):
        from sklearn.ensemble import RandomForestRegressor as _RF
        seeds = np.random.SeedSequence(self.random_state).generate_state(Y.shape[1])
        self._fit_per_output(X, Y, lambda k: _RF(
            n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features, n_jobs=self.n_jobs, random_state=int(seeds[k])))

    def _tree_predictions(self, X):
        # (n_trees, n, n_outputs)
        return np.stack([np.stack([tree.predict(X) for tree in model.estimators_]) for model in self.models], axis=-1)

    def predict_moments(self, X):
        X = self._check_predict_input(X)
        trees = self._tree_predictions(X)
        return trees.mean(axis=0), trees.var(axis=0)

    def predict_samples(self, X, n_samples: int = 100, rng=None):
        """The individual trees' predictions (n_estimators samples)."""
        return self._tree_predictions(self._check_predict_input(X))


@register_algorithm("classifier", "random_forest")
class RandomForestClassifier(Classifier):
    """
    Random forest classifier with balanced class weights; its samples are the
    individual trees' class probabilities. Warning as for the regressor.
    """

    def __init__(self, n_estimators: int = 200, min_samples_leaf: int = 1, max_features="sqrt", n_jobs: int = -1,
                 random_state: Optional[int] = None):
        super().__init__(random_state)
        self.n_estimators, self.min_samples_leaf = int(n_estimators), int(min_samples_leaf)
        self.max_features, self.n_jobs = max_features, int(n_jobs)
        _warn("Random forest uncertainty (the spread of its trees) is only a rough epistemic estimate.")

    def get_options(self):
        return {"n_estimators": self.n_estimators, "min_samples_leaf": self.min_samples_leaf,
                "max_features": self.max_features, "n_jobs": self.n_jobs, "random_state": self.random_state}

    def _fit(self, X, labels, X_val, labels_val, groups):
        from sklearn.ensemble import RandomForestClassifier as _RFC
        self.model = _RFC(n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
                          max_features=self.max_features, class_weight="balanced", n_jobs=self.n_jobs,
                          random_state=self.random_state).fit(X, labels)

    def _predict_proba(self, X):
        return self._full_proba(self.model.predict_proba(X), self.model.classes_)

    def _predict_proba_samples(self, X, n_samples, rng):
        return np.stack([self._full_proba(t.predict_proba(X), self.model.classes_) for t in self.model.estimators_])

    def _save_state(self, directory):
        if self._constant_class is None:
            joblib.dump(self.model, os.path.join(directory, "model.joblib"), compress=3)

    def _load_state(self, directory, info):
        self._restore_shape(info)
        if self._constant_class is None:
            self.model = joblib.load(os.path.join(directory, "model.joblib"))


# ======================================================================
# Exact Gaussian process
# ======================================================================

def _gp_kernel(n_inputs, nu, length_scale, noise):
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    kernel = ConstantKernel(1.0, (1e-3, 1e5)) * Matern(length_scale=np.full(n_inputs, length_scale),
                                                       length_scale_bounds=(1e-3, 1e3), nu=nu)
    if noise == "fit":
        kernel = kernel + WhiteKernel(1e-6, (1e-10, 1e-1))
    return kernel


@register_algorithm("regressor", "gaussian_process")
class GaussianProcessRegressor(_PerOutputMixin, Regressor):
    """
    Exact Gaussian process per output (scikit-learn), with a Matern kernel
    and one length scale per input. Its uncertainty is the GP posterior
    variance, the natural uncertainty for a GP.

    The training data are noise-free, but simulator outputs carry small
    numerical jitter (solver tolerances, timesteps). An exactly interpolating
    GP chases that jitter and becomes ill-conditioned, so a tiny fixed noise
    term (``jitter``) is always added; ``noise="fit"`` also fits a small white
    noise level.

    Warning raised when fitting more than ``max_points`` rows: memory grows as
    n^2 and time as n^3 (consider "sparse_gp").

    Realisations (predict_samples) are pathwise posterior samples (see
    algorithms.pathwise): each is one fixed function of the inputs, so they
    are coherent across points, batches and calls with the same seed.

    Parameters
    ----------
    nu : float
        Matern smoothness (0.5, 1.5, 2.5 or inf). Default 2.5.
    length_scale : float
        Initial length scale in unit-box units. Default 0.3.
    jitter : float
        Fixed noise variance added to the diagonal, in normalised units. Default 1e-8.
    noise : {"fixed", "fit"}
        Default "fixed".
    n_restarts_optimizer : int
        Extra random restarts of the hyperparameter fit. Default 2.
    max_points : int
        Size above which fitting warns. Default 2000.
    n_features : int
        Random Fourier features in each realisation's prior draw. Default 1024.
    """

    deterministic = True

    def __init__(self, nu: float = 2.5, length_scale: float = 0.3, jitter: float = 1e-8, noise: str = "fixed",
                 n_restarts_optimizer: int = 2, max_points: int = 2000, n_features: int = 1024,
                 random_state: Optional[int] = None):
        super().__init__(random_state)
        if noise not in ("fixed", "fit"):
            raise ValueError("noise must be 'fixed' or 'fit'.")
        if int(n_features) < 1:
            raise ValueError("n_features must be at least 1.")
        self.nu, self.length_scale, self.jitter, self.noise = float(nu), float(length_scale), float(jitter), noise
        self.n_restarts_optimizer, self.max_points = int(n_restarts_optimizer), int(max_points)
        self.n_features = int(n_features)
        self._paths = {}

    def get_options(self):
        return {"nu": self.nu, "length_scale": self.length_scale, "jitter": self.jitter, "noise": self.noise,
                "n_restarts_optimizer": self.n_restarts_optimizer, "max_points": self.max_points,
                "n_features": self.n_features, "random_state": self.random_state}

    def _fit(self, X, Y, X_val, Y_val, groups):
        from sklearn.gaussian_process import GaussianProcessRegressor as _GPR
        if X.shape[0] > self.max_points:
            _warn(f"Fitting an exact Gaussian process to {X.shape[0]} points (above max_points={self.max_points}): "
                  "memory grows as n^2 and time as n^3. Consider 'sparse_gp' or a neural network.")
        self.models = []
        self._paths = {}
        for k in range(Y.shape[1]):
            ok = ~np.isnan(Y[:, k])
            model = _GPR(kernel=_gp_kernel(X.shape[1], self.nu, self.length_scale, self.noise), alpha=self.jitter,
                         normalize_y=False, n_restarts_optimizer=self.n_restarts_optimizer,
                         random_state=self.random_state)
            self.models.append(_fit_quietly(model, X[ok], Y[ok, k], f"Gaussian process, output {k}"))

    def predict_moments(self, X):
        X = self._check_predict_input(X)
        means, variances = [], []
        for model in self.models:
            mean, std = model.predict(X, return_std=True)
            if self.noise == "fit":  # report the latent (noise-free) variance
                white = model.kernel_.k2.noise_level
                std = np.sqrt(np.maximum(std ** 2 - white, 0.0))
            means.append(mean)
            variances.append(std ** 2)
        return np.column_stack(means), np.column_stack(variances)

    # Methodology [NR-43] (discussed): pathwise posterior samples, so realisations are coherent. See
    #   docs/necessary_reading.md.
    def _path_parts(self, k: int, seed: int, n_samples: int) -> dict:
        """
        Output k's realisations for this seed (cached): f~(x) = g(x) +
        k(x, X) A^-1 (y - g(X) - e), A = K + s^2 I, e ~ N(0, s^2 I).
        """
        from scipy.linalg import solve_triangular
        if not hasattr(self, "_paths"):
            self._paths = {}
        key = (seed, n_samples, k)
        if key not in self._paths:
            model = self.models[k]
            latent = model.kernel_.k1 if self.noise == "fit" else model.kernel_      # constant * Matern
            noise = self.jitter + (model.kernel_.k2.noise_level if self.noise == "fit" else 0.0)
            variance = float(latent.k1.constant_value)
            lengthscale = np.broadcast_to(np.asarray(latent.k2.length_scale, float), (self.n_inputs,)).copy()
            nu = float(latent.k2.nu)
            omega, phase, weights, rng = pathwise.draw_parts(seed, k, self.n_inputs, nu, self.n_features, n_samples)
            centres = model.X_train_ / lengthscale
            F_train = pathwise.features(centres, omega, phase, variance)
            g = F_train @ weights
            eps = math.sqrt(noise) * rng.standard_normal(g.shape)
            y = np.asarray(model.y_train_, float).reshape(-1)
            L = model.L_                                   # A = L L^T

            def lower(B, L=L):                             # L^-1 B
                return solve_triangular(L, B, lower=True)

            # written with W = L^-1 k(X, x), as scikit-learn computes the variance, for accuracy:
            # k A^-1 B = W^T (L^-1 B); the noise draw e contributes s^2 |L^-T W|^2
            self._paths[key] = {
                "omega": omega, "phase": phase, "weights": weights, "variance": variance,
                "lengthscale": lengthscale, "nu": nu, "centres": centres, "offset": 0.0,
                "chol": L, "noise": noise,
                "coef": lower(y[:, None] - g - eps), "mean_coef": lower(y), "feature_solve": lower(F_train),
            }
        return self._paths[key]

    def predict_samples(self, X, n_samples: int = 100, rng=None):
        """
        n_samples pathwise posterior realisations, shape (n_samples, n,
        n_outputs): each one fixed function of the inputs (the same seed gives
        the same functions in every call, whatever the batch), with marginal
        variances equal to the GP's predictive variances (see pathwise).
        """
        X = self._check_predict_input(X)
        seed = int(np.random.default_rng(rng).integers(2 ** 62))
        mean, var = self.predict_moments(X)
        out = np.empty((int(n_samples), X.shape[0], len(self.models)))
        for k in range(len(self.models)):
            out[:, :, k] = pathwise.evaluate(X, self._path_parts(k, seed, int(n_samples)), mean[:, k],
                                             np.sqrt(var[:, k]))
        return out


@register_algorithm("classifier", "gaussian_process")
class GaussianProcessClassifier(Classifier):
    """
    Gaussian process classifier (scikit-learn, Laplace approximation,
    one-vs-rest for more than two classes). It gives probabilities but no
    samples, so its uncertainty is the entropy of those probabilities.

    Warning raised when fitting more than ``max_points`` rows (default 1000);
    it is slower than GP regression.
    """

    deterministic = True

    def __init__(self, nu: float = 2.5, length_scale: float = 0.3, n_restarts_optimizer: int = 0,
                 max_points: int = 1000, random_state: Optional[int] = None):
        super().__init__(random_state)
        self.nu, self.length_scale = float(nu), float(length_scale)
        self.n_restarts_optimizer, self.max_points = int(n_restarts_optimizer), int(max_points)
        self.has_uncertainty = False

    def get_options(self):
        return {"nu": self.nu, "length_scale": self.length_scale, "n_restarts_optimizer": self.n_restarts_optimizer,
                "max_points": self.max_points, "random_state": self.random_state}

    def _fit(self, X, labels, X_val, labels_val, groups):
        from sklearn.gaussian_process import GaussianProcessClassifier as _GPC
        if X.shape[0] > self.max_points:
            _warn(f"Fitting a Gaussian process classifier to {X.shape[0]} points (above max_points="
                  f"{self.max_points}): this is slow and memory-hungry.")
        self.model = _fit_quietly(_GPC(kernel=_gp_kernel(X.shape[1], self.nu, self.length_scale, "fixed"),
                                       n_restarts_optimizer=self.n_restarts_optimizer, random_state=self.random_state),
                                  X, labels, "Gaussian process classifier")

    def _predict_proba(self, X):
        return self._full_proba(self.model.predict_proba(X), self.model.classes_)

    def _save_state(self, directory):
        if self._constant_class is None:
            joblib.dump(self.model, os.path.join(directory, "model.joblib"), compress=3)

    def _load_state(self, directory, info):
        self._restore_shape(info)
        if self._constant_class is None:
            self.model = joblib.load(os.path.join(directory, "model.joblib"))


# ======================================================================
# Gradient-boosted trees
# ======================================================================

@register_algorithm("regressor", "gradient_boosting")
class GradientBoostingRegressor(_PerOutputMixin, Regressor):
    """
    Histogram gradient-boosted trees per output (scikit-learn). A strong,
    fast baseline for tabular data.

    Warning raised on construction: it has no uncertainty of its own (use an
    ensemble with bootstrap=True), and its predictions are piecewise constant.

    Parameters
    ----------
    max_iter, learning_rate, max_leaf_nodes, min_samples_leaf :
        Defaults 500, 0.05, 31, 10.
    """

    deterministic = True
    has_uncertainty = False

    def __init__(self, max_iter: int = 500, learning_rate: float = 0.05, max_leaf_nodes: int = 31,
                 min_samples_leaf: int = 10, random_state: Optional[int] = None):
        super().__init__(random_state)
        self.max_iter, self.learning_rate = int(max_iter), float(learning_rate)
        self.max_leaf_nodes, self.min_samples_leaf = int(max_leaf_nodes), int(min_samples_leaf)
        _warn("Gradient-boosted trees give no uncertainty of their own (use an ensemble with bootstrap=True), "
              "and their predictions are piecewise constant.")

    def get_options(self):
        return {"max_iter": self.max_iter, "learning_rate": self.learning_rate, "max_leaf_nodes": self.max_leaf_nodes,
                "min_samples_leaf": self.min_samples_leaf, "random_state": self.random_state}

    def _fit(self, X, Y, X_val, Y_val, groups):
        from sklearn.ensemble import HistGradientBoostingRegressor as _HGB
        self._fit_per_output(X, Y, lambda k: _HGB(
            max_iter=self.max_iter, learning_rate=self.learning_rate, max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf, early_stopping=False, random_state=self.random_state))

    def predict_moments(self, X):
        X = self._check_predict_input(X)
        mean = np.column_stack([m.predict(X) for m in self.models])
        return mean, np.zeros_like(mean)


@register_algorithm("classifier", "gradient_boosting")
class GradientBoostingClassifier(Classifier):
    """
    Histogram gradient-boosted classifier with balanced class weights. No
    samples of its own (use an ensemble with bootstrap=True for epistemic
    uncertainty); warning as for the regressor.
    """

    deterministic = True

    def __init__(self, max_iter: int = 300, learning_rate: float = 0.05, max_leaf_nodes: int = 31,
                 min_samples_leaf: int = 10, random_state: Optional[int] = None):
        super().__init__(random_state)
        self.max_iter, self.learning_rate = int(max_iter), float(learning_rate)
        self.max_leaf_nodes, self.min_samples_leaf = int(max_leaf_nodes), int(min_samples_leaf)
        self.has_uncertainty = False
        _warn("Gradient-boosted trees give no uncertainty samples of their own; use an ensemble with "
              "bootstrap=True for epistemic uncertainty.")

    def get_options(self):
        return {"max_iter": self.max_iter, "learning_rate": self.learning_rate, "max_leaf_nodes": self.max_leaf_nodes,
                "min_samples_leaf": self.min_samples_leaf, "random_state": self.random_state}

    def _fit(self, X, labels, X_val, labels_val, groups):
        from sklearn.ensemble import HistGradientBoostingClassifier as _HGBC
        self.model = _HGBC(max_iter=self.max_iter, learning_rate=self.learning_rate,
                           max_leaf_nodes=self.max_leaf_nodes, min_samples_leaf=self.min_samples_leaf,
                           class_weight="balanced", early_stopping=False, random_state=self.random_state).fit(X, labels)

    def _predict_proba(self, X):
        return self._full_proba(self.model.predict_proba(X), self.model.classes_)

    def _save_state(self, directory):
        if self._constant_class is None:
            joblib.dump(self.model, os.path.join(directory, "model.joblib"), compress=3)

    def _load_state(self, directory, info):
        self._restore_shape(info)
        if self._constant_class is None:
            self.model = joblib.load(os.path.join(directory, "model.joblib"))


# ======================================================================
# RBF interpolation
# ======================================================================

@register_algorithm("regressor", "rbf")
class RBFRegressor(_PerOutputMixin, Regressor):
    """
    Radial-basis-function interpolation per output (SciPy RBFInterpolator):
    exact, smooth interpolation, a good deterministic baseline for small
    datasets.

    Warnings raised: on construction, that it has no uncertainty (a bootstrap
    ensemble gives only a rough one); when fitting more than ``max_points``
    rows without ``neighbors``, that the cost grows like an exact GP's
    (set neighbors to use only the nearest points).

    Parameters
    ----------
    kernel : str
        Default "thin_plate_spline".
    smoothing : float
        0 interpolates exactly. Default 0.
    neighbors : int or None
        Use only this many nearest points per prediction. Default None (all).
    max_points : int
        Default 3000.
    """

    deterministic = True
    has_uncertainty = False

    def __init__(self, kernel: str = "thin_plate_spline", smoothing: float = 0.0, neighbors: Optional[int] = None,
                 epsilon: Optional[float] = None, max_points: int = 3000, random_state: Optional[int] = None):
        super().__init__(random_state)
        self.kernel, self.smoothing = kernel, float(smoothing)
        self.neighbors = None if neighbors is None else int(neighbors)
        self.epsilon = None if epsilon is None else float(epsilon)
        self.max_points = int(max_points)
        _warn("RBF interpolation gives no uncertainty; an ensemble with bootstrap=True gives only a rough one.")

    def get_options(self):
        return {"kernel": self.kernel, "smoothing": self.smoothing, "neighbors": self.neighbors,
                "epsilon": self.epsilon, "max_points": self.max_points, "random_state": self.random_state}

    def _fit(self, X, Y, X_val, Y_val, groups):
        from scipy.interpolate import RBFInterpolator
        if X.shape[0] > self.max_points and self.neighbors is None:
            _warn(f"RBF interpolation on {X.shape[0]} points without neighbors: memory grows as n^2 and time as "
                  "n^3, like an exact GP. Set neighbors (e.g. 50) to use only the nearest points.")
        options = {"kernel": self.kernel, "smoothing": self.smoothing, "neighbors": self.neighbors}
        if self.epsilon is not None:
            options["epsilon"] = self.epsilon
        models = []
        for k in range(Y.shape[1]):
            ok = ~np.isnan(Y[:, k])
            # bootstrap resamples repeat points; drop exact duplicates, which make the system singular
            Xk, idx = np.unique(X[ok], axis=0, return_index=True)
            models.append(RBFInterpolator(Xk, Y[ok, k][idx], **options))
        self.models = models

    def predict_moments(self, X):
        X = self._check_predict_input(X)
        mean = np.column_stack([m(X) for m in self.models])
        return mean, np.zeros_like(mean)
