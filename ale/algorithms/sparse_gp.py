#!/usr/bin/env python3
"""
Sparse variational Gaussian process regression (GPyTorch, optional).

A GP approximated with a set of learned inducing points, trained by
stochastic variational inference in minibatches. It keeps a GP's calibrated
uncertainty for datasets too large for an exact GP, and runs on a GPU.
"""

from __future__ import annotations

import os
import warnings
from typing import Optional

import numpy as np
import torch

from . import pathwise
from .base import EmulatorWarning, Regressor, register_algorithm
from .neural import resolve_device


def _require_gpytorch():
    try:
        with warnings.catch_warnings():
            # GPyTorch's dependencies use torch.jit.script, which PyTorch now flags as deprecated
            warnings.filterwarnings("ignore", message=".*torch.jit.script.*", category=FutureWarning)
            import gpytorch
    except ImportError:
        raise ImportError(
            "The 'sparse_gp' algorithm needs the optional GPyTorch package: pip install gpytorch"
        ) from None
    return gpytorch


def _build_model(gpytorch, inducing_points, nu):
    class _SVGP(gpytorch.models.ApproximateGP):
        def __init__(self, inducing):
            distribution = gpytorch.variational.CholeskyVariationalDistribution(inducing.shape[0])
            strategy = gpytorch.variational.VariationalStrategy(
                self, inducing, distribution, learn_inducing_locations=True)
            super().__init__(strategy)
            self.mean_module = gpytorch.means.ConstantMean()
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=inducing.shape[1]))

        def forward(self, x):
            return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

    return _SVGP(inducing_points)


@register_algorithm("regressor", "sparse_gp")
class SparseGPRegressor(Regressor):
    """
    Sparse variational GP per output (GPyTorch), Matern kernel with one length
    scale per input. Predictions report the latent function's variance (no
    observation noise, since the simulator data are noise-free); a small
    likelihood noise is still needed for training.

    Warning raised on construction: its accuracy depends on the number of
    inducing points, and it needs the optional GPyTorch package.

    Realisations (predict_samples) are pathwise samples of the variational
    posterior (see algorithms.pathwise): each is one fixed function of the
    inputs, so they are coherent across points, batches and calls with the
    same seed.

    Parameters
    ----------
    num_inducing : int
        Inducing points per output (capped at the number of training points).
        Default 256.
    nu : float
        Matern smoothness (0.5, 1.5 or 2.5). Default 2.5.
    learning_rate, epochs, batch_size :
        Adam training settings. Defaults 0.01, 300, 1024.
    min_noise : float
        Lower bound on the training likelihood noise variance. Default 1e-6.
    device : str
        "auto", "cpu", "cuda" or "cuda:<index>".
    n_features : int
        Random Fourier features in each realisation's prior draw. Default 1024.
    """

    deterministic = True

    def __init__(self, num_inducing: int = 256, nu: float = 2.5, learning_rate: float = 0.01, epochs: int = 300,
                 batch_size: int = 1024, min_noise: float = 1e-6, device="auto", n_features: int = 1024,
                 random_state: Optional[int] = None):
        super().__init__(random_state)
        _require_gpytorch()
        if nu not in (0.5, 1.5, 2.5):
            raise ValueError("nu must be 0.5, 1.5 or 2.5 for the sparse GP.")
        self.num_inducing, self.nu, self.learning_rate = int(num_inducing), float(nu), float(learning_rate)
        self.epochs, self.batch_size, self.min_noise = int(epochs), int(batch_size), float(min_noise)
        if int(n_features) < 1:
            raise ValueError("n_features must be at least 1.")
        self.n_features = int(n_features)
        self._paths = {}
        self.device_option = device if isinstance(device, str) or device is None else str(device)
        warnings.warn("The sparse GP's accuracy depends on the number of inducing points (num_inducing); check it "
                      "against validation data.", EmulatorWarning, stacklevel=2)
        self.models, self.likelihoods, self.inducing_counts = [], [], []

    @property
    def device(self):
        return resolve_device(self.device_option)

    def get_options(self):
        return {"num_inducing": self.num_inducing, "nu": self.nu, "learning_rate": self.learning_rate,
                "epochs": self.epochs, "batch_size": self.batch_size, "min_noise": self.min_noise,
                "device": self.device_option, "n_features": self.n_features, "random_state": self.random_state}

    def _new_likelihood(self, gpytorch):
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(self.min_noise))
        likelihood.noise = max(1e-4, 10 * self.min_noise)
        return likelihood

    def _fit(self, X, Y, X_val, Y_val, groups):
        gpytorch = _require_gpytorch()
        rng = self._rng()
        seed = int(np.random.SeedSequence(self.random_state).generate_state(1)[0])
        self.models, self.likelihoods, self.inducing_counts = [], [], []
        self._paths = {}
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed % (2 ** 63))
            for k in range(Y.shape[1]):
                ok = ~np.isnan(Y[:, k])
                x = torch.as_tensor(X[ok], dtype=torch.float32, device=self.device)
                y = torch.as_tensor(Y[ok, k], dtype=torch.float32, device=self.device)
                m = min(self.num_inducing, x.shape[0])
                inducing = x[torch.as_tensor(rng.choice(x.shape[0], m, replace=False), device=self.device)].clone()
                model = _build_model(gpytorch, inducing, self.nu).to(self.device)
                likelihood = self._new_likelihood(gpytorch).to(self.device)
                model.train(), likelihood.train()
                optimizer = torch.optim.Adam(list(model.parameters()) + list(likelihood.parameters()),
                                             lr=self.learning_rate)
                elbo = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=x.shape[0])
                batch = min(self.batch_size, x.shape[0])
                for _ in range(self.epochs):
                    order = torch.randperm(x.shape[0], device=self.device)
                    for start in range(0, x.shape[0], batch):
                        idx = order[start:start + batch]
                        optimizer.zero_grad(set_to_none=True)
                        loss = -elbo(model(x[idx]), y[idx])
                        loss.backward()
                        optimizer.step()
                model.eval(), likelihood.eval()
                self.models.append(model)
                self.likelihoods.append(likelihood)
                self.inducing_counts.append(m)

    def predict_moments(self, X):
        gpytorch = _require_gpytorch()
        X = self._check_predict_input(X)
        means, variances = [], []
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            for model in self.models:
                out_mean, out_var = [], []
                for start in range(0, X.shape[0], 65_536):
                    x = torch.as_tensor(X[start:start + 65_536], dtype=torch.float32, device=self.device)
                    latent = model(x)  # the latent function, without likelihood noise
                    out_mean.append(latent.mean.cpu().numpy())
                    out_var.append(latent.variance.clamp(min=0).cpu().numpy())
                means.append(np.concatenate(out_mean))
                variances.append(np.concatenate(out_var))
        return np.column_stack(means).astype(float), np.column_stack(variances).astype(float)

    # Methodology [NR-43] (discussed): pathwise posterior samples, so realisations are coherent. See
    #   docs/necessary_reading.md.
    def _path_parts(self, k: int, seed: int, n_samples: int) -> dict:
        """
        Output k's realisations for this seed (cached): f~(x) = mu0 + g(x) +
        k(x, Z) K_ZZ^-1 (L v - g(Z)), with v ~ q(v) = N(m, C C^T) the whitened
        variational distribution (GPyTorch's VariationalStrategy is whitened:
        K_ZZ = L L^T, with its jitter).
        """
        if not hasattr(self, "_paths"):
            self._paths = {}
        key = (seed, n_samples, k)
        if key not in self._paths:
            model = self.models[k]
            strategy = model.variational_strategy
            with torch.no_grad():
                Z = strategy.inducing_points.detach().cpu().double().numpy()
                q = strategy._variational_distribution
                m = q.variational_mean.detach().cpu().double().numpy()
                C = torch.tril(q.chol_variational_covar.detach()).cpu().double().numpy()
                variance = float(model.covar_module.outputscale.detach().cpu())
                lengthscale = model.covar_module.base_kernel.lengthscale.detach().cpu().double().numpy().ravel()
                offset = float(model.mean_module.constant.detach().cpu())
            jitter = float(strategy.jitter_val) if getattr(strategy, "jitter_val", None) is not None else 1e-4
            nu = float(model.covar_module.base_kernel.nu)
            omega, phase, weights, rng = pathwise.draw_parts(seed, k, Z.shape[1], nu, self.n_features, n_samples)
            centres = Z / lengthscale
            K = variance * pathwise.matern(pathwise.scaled_distance(centres, centres), nu) + jitter * np.eye(len(Z))
            L = np.linalg.cholesky(K)

            def solve(B):  # K_ZZ^-1 B
                return np.linalg.solve(L.T, np.linalg.solve(L, B))

            F_z = pathwise.features(centres, omega, phase, variance)
            v = m[:, None] + C @ rng.standard_normal((len(Z), n_samples))
            H = solve(L @ C)                                     # the inducing draws contribute |k H|^2
            self._paths[key] = {
                "omega": omega, "phase": phase, "weights": weights, "variance": variance,
                "lengthscale": lengthscale, "nu": nu, "centres": centres, "offset": offset,
                "coef": solve(L @ v - F_z @ weights), "mean_coef": solve(L @ m), "feature_solve": solve(F_z),
                "inducing_matrix": H,
            }
        return self._paths[key]

    def predict_samples(self, X, n_samples: int = 100, rng=None):
        """
        n_samples pathwise realisations of the variational posterior, shape
        (n_samples, n, n_outputs): each one fixed function of the inputs (the
        same seed gives the same functions in every call, whatever the batch),
        with marginal variances equal to the predictive variances (see pathwise).
        """
        X = self._check_predict_input(X)
        seed = int(np.random.default_rng(rng).integers(2 ** 62))
        mean, var = self.predict_moments(X)
        out = np.empty((int(n_samples), X.shape[0], len(self.models)))
        for k in range(len(self.models)):
            out[:, :, k] = pathwise.evaluate(X, self._path_parts(k, seed, int(n_samples)), mean[:, k],
                                             np.sqrt(var[:, k]))
        return out

    def _state_info(self):
        return {**Regressor._state_info(self), "inducing_counts": self.inducing_counts}

    def _save_state(self, directory):
        for k, (model, likelihood) in enumerate(zip(self.models, self.likelihoods)):
            torch.save(model.state_dict(), os.path.join(directory, f"model_{k}.pt"))
            torch.save(likelihood.state_dict(), os.path.join(directory, f"likelihood_{k}.pt"))

    def _load_state(self, directory, info):
        gpytorch = _require_gpytorch()
        self._restore_shape(info)
        self.inducing_counts = [int(m) for m in info["inducing_counts"]]
        self.models, self.likelihoods = [], []
        self._paths = {}
        for k, m in enumerate(self.inducing_counts):
            model = _build_model(gpytorch, torch.zeros(m, self.n_inputs), self.nu).to(self.device)
            model.load_state_dict(torch.load(os.path.join(directory, f"model_{k}.pt"),
                                             map_location=self.device, weights_only=True))
            likelihood = self._new_likelihood(gpytorch).to(self.device)
            likelihood.load_state_dict(torch.load(os.path.join(directory, f"likelihood_{k}.pt"),
                                                  map_location=self.device, weights_only=True))
            model.eval(), likelihood.eval()
            self.models.append(model)
            self.likelihoods.append(likelihood)
