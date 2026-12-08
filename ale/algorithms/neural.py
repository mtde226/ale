#!/usr/bin/env python3
"""
Neural-network regressors and classifiers (PyTorch multilayer perceptrons).

All the networks of one model (every output x every ensemble member) are held
as one batched network whose weights have a leading model dimension, so they
train together in one pass, which keeps a GPU busy even when each network is
small. The networks stay independent: each has its own initialisation, its
own shuffling of the training rows, its own loss and its own early stopping
(it keeps its own best weights). Only the learning-rate schedule is shared.

Regression layout: by default one network per output; single_network=True
uses one network predicting every output. Uncertainty comes from ensemble
members (n_members) and/or MC dropout (mc_dropout_samples > 0, which needs
dropout > 0).
"""

from __future__ import annotations

import math
import os
import warnings
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .base import (
    Classifier, EmulatorWarning, Regressor, group_validation_split, register_algorithm,
)

_ACTIVATIONS = {
    "relu": torch.relu,
    "silu": F.silu,
    "gelu": F.gelu,
    "tanh": torch.tanh,
}
_PREDICT_CHUNK = 65_536  # rows per forward pass when predicting
#: Default dropout rate: every network is a member of a deep ensemble with MC dropout.
DEFAULT_DROPOUT = 0.2
#: Default ensemble members per network (the standard for inference; lower it for quick experiments).
DEFAULT_MEMBERS = 30
#: Default MC dropout passes per member when dropout is on (members x passes samples in all).
DEFAULT_MC_DROPOUT_SAMPLES = 20


def resolve_device(device="auto") -> torch.device:
    """
    "auto" (a GPU if one is available, else the CPU), "cpu", "cuda",
    "cuda:<index>", or a torch.device.

    Raises
    ------
    RuntimeError
        If a GPU is requested but not available.
    """
    if isinstance(device, torch.device):
        resolved = device
    elif device is None or device == "auto":
        resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved = torch.device(device)
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"Device '{device}' was requested but no CUDA GPU is available.")
        if resolved.index is not None and resolved.index >= torch.cuda.device_count():
            raise RuntimeError(f"Device '{device}' was requested but only {torch.cuda.device_count()} GPU(s) exist.")
    return resolved


# Methodology [NR-10] (discussed): deep ensemble trained as one batched model; dropout masks shared by all rows within
#   a pass (coherent realisations). See docs/necessary_reading.md.
class BatchedMLP(nn.Module):
    """
    n_models independent multilayer perceptrons evaluated together. Input has
    shape (n_models, batch, n_inputs); output (n_models, batch, n_outputs).
    """

    def __init__(self, n_models: int, n_inputs: int, hidden: Sequence[int], n_outputs: int,
                 activation: str = "silu", dropout: float = 0.0, seed: int = 0):
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(_ACTIVATIONS)} (got {activation!r}).")
        self.activation, self.dropout = activation, float(dropout)
        sizes = [n_inputs, *hidden, n_outputs]
        generator = torch.Generator().manual_seed(int(seed) % (2 ** 63))
        weights, biases = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            bound = 1.0 / math.sqrt(fan_in)  # the nn.Linear default initialisation
            weights.append(nn.Parameter((torch.rand(n_models, fan_in, fan_out, generator=generator) * 2 - 1) * bound))
            biases.append(nn.Parameter((torch.rand(n_models, 1, fan_out, generator=generator) * 2 - 1) * bound))
        self.weights, self.biases = nn.ParameterList(weights), nn.ParameterList(biases)

    def forward(self, x, masks=None):
        """
        masks: optional list of fixed dropout masks, one per hidden layer, of
        shape (n_models, 1, width), applied to every row alike (see
        dropout_masks). Without them, training mode uses ordinary dropout.
        """
        act = _ACTIVATIONS[self.activation]
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = torch.baddbmm(b, x, w)
            if i < last:
                x = act(x)
                if masks is not None:
                    x = x * masks[i]
                elif self.dropout > 0:
                    x = F.dropout(x, self.dropout, self.training)
        return x

    def dropout_masks(self, seed: int, device) -> list:
        """
        One dropout mask per hidden layer and network, shared by every input
        row, scaled by 1 / keep as in ordinary dropout. A fixed set of masks is
        one fixed thinned network, so its predictions depend only on the input.
        """
        keep = 1.0 - self.dropout
        generator = torch.Generator().manual_seed(int(seed) % (2 ** 63))
        masks = []
        for w in self.weights[:-1]:
            draw = torch.rand(w.shape[0], 1, w.shape[2], generator=generator) < keep
            masks.append((draw.to(w.dtype) / keep).to(device))
        return masks


# ======================================================================
# Shared training loop
# ======================================================================

def _train(module, n_rows, batch_fn, val_loss_fn, options, device, seed):
    """
    Train all networks of module together.

    batch_fn(idx) returns the per-network loss (n_models,) for row indices idx
    of shape (n_models, batch). val_loss_fn() returns the per-network
    validation loss. Each network keeps the weights from its best validation
    epoch; training stops when every network has gone `patience` epochs
    without improving, or after max_epochs.
    """
    n_models = module.weights[0].shape[0]
    optimizer = torch.optim.AdamW(module.parameters(), lr=options["learning_rate"],
                                  weight_decay=options["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=options["lr_patience"], min_lr=options["min_learning_rate"])
    generator = torch.Generator(device=device).manual_seed(int(seed) % (2 ** 63))
    batch_size = min(int(options["batch_size"]), n_rows)

    best = [p.detach().clone() for p in module.parameters()]
    best_loss = torch.full((n_models,), math.inf, device=device)
    stale = torch.zeros(n_models, dtype=torch.long, device=device)
    epochs = 0
    for epochs in range(1, int(options["max_epochs"]) + 1):
        module.train()
        order = torch.argsort(torch.rand(n_models, n_rows, generator=generator, device=device), dim=1)
        for start in range(0, n_rows, batch_size):
            loss = batch_fn(order[:, start:start + batch_size]).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        module.eval()
        with torch.no_grad():
            val = val_loss_fn()
            improved = val < best_loss
            if improved.any():
                for p, b in zip(module.parameters(), best):
                    b[improved] = p.detach()[improved]
                best_loss = torch.where(improved, val, best_loss)
            stale = torch.where(improved, torch.zeros_like(stale), stale + 1)
        scheduler.step(float(val.mean()))
        if bool((stale >= options["patience"]).all()):
            break
    with torch.no_grad():
        for p, b in zip(module.parameters(), best):
            p.copy_(b)
    return {"epochs": epochs, "best_validation_loss": best_loss.cpu().numpy().tolist()}


def _split_validation(X, groups, X_val, fraction, rng):
    """Training rows and validation arrays: the given validation set, an internal grouped split, or None."""
    if X_val is not None:
        return np.arange(X.shape[0]), None
    split = group_validation_split(X.shape[0], groups, fraction, rng)
    return (np.arange(X.shape[0]), None) if split is None else split


class _NeuralBase:
    """Options and device handling shared by the regressor and classifier."""

    def _init_options(self, hidden, activation, dropout, learning_rate, weight_decay, batch_size, max_epochs,
                      patience, lr_patience, min_learning_rate, validation_fraction, n_members,
                      mc_dropout_samples, device):
        if int(n_members) < 1:
            raise ValueError("n_members must be at least 1.")
        if not 0 <= float(dropout) < 1:
            raise ValueError("dropout must be in [0, 1).")
        if mc_dropout_samples is None:  # default: MC dropout whenever dropout is on
            mc_dropout_samples = DEFAULT_MC_DROPOUT_SAMPLES if float(dropout) > 0 else 0
        if int(mc_dropout_samples) < 0:
            raise ValueError("mc_dropout_samples must be >= 0.")
        if int(mc_dropout_samples) > 0 and float(dropout) == 0:
            raise ValueError("MC dropout (mc_dropout_samples > 0) needs dropout > 0.")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(_ACTIVATIONS)} (got {activation!r}).")
        self.options = {
            "hidden": [int(h) for h in hidden], "activation": activation, "dropout": float(dropout),
            "learning_rate": float(learning_rate), "weight_decay": float(weight_decay),
            "batch_size": int(batch_size), "max_epochs": int(max_epochs), "patience": int(patience),
            "lr_patience": int(lr_patience), "min_learning_rate": float(min_learning_rate),
            "validation_fraction": float(validation_fraction), "n_members": int(n_members),
            "mc_dropout_samples": int(mc_dropout_samples),
        }
        self.device_option = device if isinstance(device, str) or device is None else str(device)
        self.history = None
        self.module = None
        self._initial_state = None
        self.warm_started = False

    @property
    def device(self) -> torch.device:
        return resolve_device(self.device_option)

    def _seed(self, offset: int = 0) -> int:
        return int(np.random.SeedSequence(self.random_state).generate_state(1)[0]) + offset

    def _tensor(self, array, dtype=torch.float32):
        return torch.as_tensor(np.asarray(array), dtype=dtype, device=self.device)

    def _sync_device(self):
        """
        Move the networks to the current device (device_option) if they are
        elsewhere, e.g. after a model saved on a GPU is loaded and its
        device_option is set to "cpu".
        """
        device = self.device
        if self.module is not None and next(self.module.parameters()).device != device:
            self.module.to(device)

    def _forward_chunks(self, X, masks=None):
        """Run every network on X (n, n_inputs) in chunks; returns (n_models, n, n_out) as NumPy."""
        self._sync_device()
        n_models = self.module.weights[0].shape[0]
        self.module.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, X.shape[0], _PREDICT_CHUNK):
                x = self._tensor(X[start:start + _PREDICT_CHUNK])
                outputs.append(self.module(x.unsqueeze(0).expand(n_models, -1, -1), masks).cpu().numpy())
        return np.concatenate(outputs, axis=1)

    def _passes(self, X, n_passes: int, seed: int):
        """
        n_passes MC dropout passes; returns (n_passes, n_models, n, n_out).

        Pass t uses masks drawn from seed + t and shared by every row, so it is
        one fixed thinned network: a point's prediction depends only on the
        point and the seed, never on the other points in the batch. That keeps
        predict_moments a deterministic function of the inputs (needed for
        MCMC), and makes each pass a smooth function across points.
        """
        self._sync_device()
        out = []
        for t in range(n_passes):
            masks = self.module.dropout_masks(seed + t, self.device)
            out.append(self._forward_chunks(X, masks))
        return np.stack(out)

    def warm_start_from(self, previous) -> bool:
        """
        Start the next fit from the weights of ``previous``, a fitted model of
        the same class (e.g. the one trained in the last round), instead of a
        fresh random initialisation. Used only if the layouts match (inputs,
        outputs, members, hidden layers); otherwise the fit starts fresh, with
        a warning. Training then proceeds as usual (early stopping on the
        validation data), usually in far fewer epochs. Returns whether the
        weights were taken.
        """
        self._initial_state = None
        if previous is None or type(previous) is not type(self) or getattr(previous, "module", None) is None:
            return False
        self._initial_state = {k: v.detach().cpu().clone() for k, v in previous.module.state_dict().items()}
        return True

    def _load_initial_state(self) -> bool:
        """Load the warm-start weights into the freshly built module, if they fit."""
        state, self._initial_state = self._initial_state, None
        if state is None:
            return False
        own = self.module.state_dict()
        if set(own) != set(state) or any(own[k].shape != state[k].shape for k in own):
            warnings.warn("Warm start skipped: the previous model's layout differs (inputs, outputs, members or "
                          "hidden layers); training starts from a fresh initialisation.", EmulatorWarning)
            return False
        self.module.load_state_dict({k: v.to(self.device) for k, v in state.items()})
        return True

    def _save_module(self, directory):
        torch.save(self.module.state_dict(), os.path.join(directory, "weights.pt"))

    def _load_module(self, directory, n_models, n_inputs, n_out):
        self.module = BatchedMLP(n_models, n_inputs, self.options["hidden"], n_out,
                                 self.options["activation"], self.options["dropout"]).to(self.device)
        state = torch.load(os.path.join(directory, "weights.pt"), map_location=self.device, weights_only=True)
        self.module.load_state_dict(state)
        self.module.eval()


# ======================================================================
# Regressor
# ======================================================================

@register_algorithm("regressor", "neural_network")
# Methodology [NR-10] (discussed): defaults: 30 members, dropout 0.2, 20 MC-dropout passes (600 realisations). See
#   docs/necessary_reading.md.
class NeuralNetworkRegressor(_NeuralBase, Regressor):
    """
    Multilayer-perceptron regressor; by default one network per output.

    Parameters
    ----------
    hidden : sequence of int
        Hidden layer widths. Default (64, 64, 64).
    activation : {"silu", "relu", "gelu", "tanh"}
        Default "silu" (smooth, which suits smooth simulator outputs).
    dropout : float
        Dropout probability after each hidden layer. Default 0.2 (with the
        default MC dropout passes, every member is an MC-dropout network);
        0 turns dropout, and with it MC dropout, off.
    learning_rate, weight_decay : float
        AdamW settings. Defaults 1e-3 and 0.
    batch_size, max_epochs : int
        Defaults 256 and 2000.
    patience : int
        Epochs without validation improvement before a network stops
        improving its kept weights; training ends when all have stopped.
        Default 50.
    lr_patience, min_learning_rate :
        The learning rate halves after lr_patience epochs without improvement
        of the mean validation loss, down to min_learning_rate.
    validation_fraction : float
        Share of groups (runs) held out for early stopping when no validation
        data are given. Default 0.1.
    n_members : int
        Ensemble members per network. Default 30.
    mc_dropout_samples : int, optional
        Dropout passes per member for MC dropout (0 = off; needs dropout > 0).
        Default: 20 when dropout > 0, else 0. Predictions pool all
        n_members x passes networks (a deep ensemble with MC dropout).
    single_network : bool
        One network for all outputs instead of one per output.
    device : str or torch.device
        "auto", "cpu", "cuda" or "cuda:<index>".
    random_state : int, optional
    """

    def __init__(self, hidden: Sequence[int] = (64, 64, 64), activation: str = "silu",
                 dropout: float = DEFAULT_DROPOUT,
                 learning_rate: float = 1e-3, weight_decay: float = 0.0, batch_size: int = 256,
                 max_epochs: int = 2000, patience: int = 50, lr_patience: int = 20,
                 min_learning_rate: float = 1e-6, validation_fraction: float = 0.1, n_members: int = DEFAULT_MEMBERS,
                 mc_dropout_samples: Optional[int] = None, single_network: bool = False, device="auto",
                 random_state: Optional[int] = None):
        Regressor.__init__(self, random_state)
        self._init_options(hidden, activation, dropout, learning_rate, weight_decay, batch_size, max_epochs,
                           patience, lr_patience, min_learning_rate, validation_fraction, n_members,
                           mc_dropout_samples, device)
        self.single_network = bool(single_network)
        self.has_uncertainty = self.options["n_members"] > 1 or self.options["mc_dropout_samples"] > 0

    def get_options(self) -> dict:
        return {**self.options, "single_network": self.single_network, "device": self.device_option,
                "random_state": self.random_state}

    @property
    def _layout(self):
        """(networks per member, outputs per network)."""
        return (1, self.n_outputs) if self.single_network else (self.n_outputs, 1)

    def _fit(self, X, Y, X_val, Y_val, groups):
        members = self.options["n_members"]
        per_member, n_out = self._layout
        n_models = members * per_member
        seed = self._seed()

        train_rows, val_rows = _split_validation(X, groups, X_val, self.options["validation_fraction"], self._rng())
        if X_val is None and val_rows is not None:
            X_val, Y_val = X[val_rows], Y[val_rows]
        X_train, Y_train = X[train_rows], Y[train_rows]
        if X_val is None:
            warnings.warn("Too few runs for a validation split; early stopping uses the training loss.",
                          EmulatorWarning)
            X_val, Y_val = X_train, Y_train

        def per_model_targets(Yarr):
            # (n_models, n, n_out): network m = member i, output k predicts column k (or all columns)
            cols = np.arange(self.n_outputs)
            if self.single_network:
                stacked = np.broadcast_to(Yarr, (members,) + Yarr.shape)
            else:
                stacked = np.tile(Yarr.T[:, :, np.newaxis], (members, 1, 1))  # (members * K, n, 1)
            target = self._tensor(np.nan_to_num(stacked))
            mask = self._tensor(~np.isnan(stacked))
            return target, mask

        x_train = self._tensor(X_train)
        t_train, m_train = per_model_targets(Y_train)
        x_val = self._tensor(X_val)
        t_val, m_val = per_model_targets(Y_val)
        model_index = torch.arange(n_models, device=self.device)[:, None]

        self.module = BatchedMLP(n_models, self.n_inputs, self.options["hidden"], n_out,
                                 self.options["activation"], self.options["dropout"], seed).to(self.device)
        self.warm_started = self._load_initial_state()

        def masked_mse(pred, target, mask):
            return ((pred - target) ** 2 * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp(min=1)

        def batch_loss(idx):
            pred = self.module(x_train[idx])
            return masked_mse(pred, t_train[model_index, idx], m_train[model_index, idx])

        def val_loss():
            pred = self.module(x_val.unsqueeze(0).expand(n_models, -1, -1))
            return masked_mse(pred, t_val, m_val)

        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed % (2 ** 63))
            self.history = _train(self.module, X_train.shape[0], batch_loss, val_loss, self.options,
                                  self.device, seed + 1)
        self.module.eval()

    def _member_outputs(self, raw):
        """(..., n_models, n, n_out) -> (..., members, n, n_outputs)."""
        members = self.options["n_members"]
        if self.single_network:
            return raw
        lead = raw.shape[:-3]
        n = raw.shape[-2]
        per_member = raw.reshape(lead + (members, self.n_outputs, n))
        return np.swapaxes(per_member, -1, -2)

    def predict_samples(self, X, n_samples: int = 100, rng=None):
        """
        Members' predictions; with MC dropout, every member's dropout passes
        (enough passes for n_samples in total). Shape (S, n, n_outputs).
        """
        X = self._check_predict_input(X)
        members = self.options["n_members"]
        if self.options["mc_dropout_samples"] > 0:
            n_passes = max(1, math.ceil(n_samples / members))
            seed = int(np.random.default_rng(rng).integers(2 ** 62))
            raw = self._passes(X, n_passes, seed)                      # (T, n_models, n, n_out)
            out = self._member_outputs(raw)                            # (T, members, n, K)
            return out.reshape((-1,) + out.shape[-2:])[:n_samples]
        return self._member_outputs(self._forward_chunks(X))

    def predict_moments(self, X):
        X = self._check_predict_input(X)
        members = self.options["n_members"]
        passes = self.options["mc_dropout_samples"]
        if passes > 0:
            raw = self._passes(X, passes, self._seed(7))
            samples = self._member_outputs(raw).reshape((-1, X.shape[0], self.n_outputs))
        else:
            samples = self._member_outputs(self._forward_chunks(X))
        if samples.shape[0] == 1:
            return samples[0], np.zeros_like(samples[0])
        return samples.mean(axis=0), samples.var(axis=0)

    def _state_info(self):
        return {**Regressor._state_info(self), "history": self.history, "warm_started": self.warm_started}

    def _save_state(self, directory):
        self._save_module(directory)

    def _load_state(self, directory, info):
        self._restore_shape(info)
        self.history = info.get("history")
        self.warm_started = bool(info.get("warm_started", False))
        per_member, n_out = self._layout
        self._load_module(directory, self.options["n_members"] * per_member, self.n_inputs, n_out)


# ======================================================================
# Classifier
# ======================================================================

@register_algorithm("classifier", "neural_network")
class NeuralNetworkClassifier(_NeuralBase, Classifier):
    """
    Multilayer-perceptron classifier with a class-weighted cross-entropy loss
    (each class contributes equally however rare it is). Options as for
    NeuralNetworkRegressor; uncertainty from members and/or MC dropout.
    """

    def __init__(self, hidden: Sequence[int] = (64, 64, 64), activation: str = "silu",
                 dropout: float = DEFAULT_DROPOUT,
                 learning_rate: float = 1e-3, weight_decay: float = 0.0, batch_size: int = 256,
                 max_epochs: int = 2000, patience: int = 50, lr_patience: int = 20,
                 min_learning_rate: float = 1e-6, validation_fraction: float = 0.1, n_members: int = DEFAULT_MEMBERS,
                 mc_dropout_samples: Optional[int] = None, device="auto", random_state: Optional[int] = None):
        Classifier.__init__(self, random_state)
        self._init_options(hidden, activation, dropout, learning_rate, weight_decay, batch_size, max_epochs,
                           patience, lr_patience, min_learning_rate, validation_fraction, n_members,
                           mc_dropout_samples, device)
        self.has_uncertainty = self.options["n_members"] > 1 or self.options["mc_dropout_samples"] > 0

    def get_options(self) -> dict:
        return {**self.options, "device": self.device_option, "random_state": self.random_state}

    def _fit(self, X, labels, X_val, labels_val, groups):
        members = self.options["n_members"]
        seed = self._seed()
        train_rows, val_rows = _split_validation(X, groups, X_val, self.options["validation_fraction"], self._rng())
        if X_val is None and val_rows is not None:
            X_val, labels_val = X[val_rows], labels[val_rows]
        X_train, y_train = X[train_rows], labels[train_rows]
        if X_val is None:
            warnings.warn("Too few runs for a validation split; early stopping uses the training loss.",
                          EmulatorWarning)
            X_val, labels_val = X_train, y_train

        weights = self._tensor(self._balanced_weights(y_train, self.n_classes))
        # classes never seen in training get probability exactly 0 at prediction
        self.present_classes = np.bincount(labels, minlength=self.n_classes) > 0
        x_train, t_train = self._tensor(X_train), self._tensor(y_train, torch.long)
        x_val, t_val = self._tensor(X_val), self._tensor(np.asarray(labels_val), torch.long)
        self.module = BatchedMLP(members, self.n_inputs, self.options["hidden"], self.n_classes,
                                 self.options["activation"], self.options["dropout"], seed).to(self.device)
        self.warm_started = self._load_initial_state()

        def weighted_ce(logits, target):
            # logits (M, b, C), target (M, b)
            ce = F.cross_entropy(logits.reshape(-1, self.n_classes), target.reshape(-1), reduction="none")
            w = weights[target.reshape(-1)]
            return ((ce * w).reshape(target.shape)).sum(dim=1) / w.reshape(target.shape).sum(dim=1).clamp(min=1e-12)

        def batch_loss(idx):
            return weighted_ce(self.module(x_train[idx]), t_train[idx])

        def val_loss():
            logits = self.module(x_val.unsqueeze(0).expand(members, -1, -1))
            return weighted_ce(logits, t_val.unsqueeze(0).expand(members, -1))

        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed % (2 ** 63))
            self.history = _train(self.module, X_train.shape[0], batch_loss, val_loss, self.options,
                                  self.device, seed + 1)
        self.module.eval()

    def _softmax(self, logits):
        logits = np.where(self.present_classes, logits, -np.inf)
        logits = logits - logits.max(axis=-1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=-1, keepdims=True)

    def _samples(self, X, n_passes, seed):
        if self.options["mc_dropout_samples"] > 0:
            raw = self._passes(X, n_passes, seed)                     # (T, members, n, C)
            return self._softmax(raw).reshape((-1,) + raw.shape[-2:])
        return self._softmax(self._forward_chunks(X))  # (members, n, C)

    def _predict_proba(self, X):
        return self._samples(X, self.options["mc_dropout_samples"], self._seed(7)).mean(axis=0)

    def _predict_proba_samples(self, X, n_samples, rng):
        n_passes = max(1, math.ceil(n_samples / self.options["n_members"]))
        seed = int(np.random.default_rng(rng).integers(2 ** 62))
        samples = self._samples(X, n_passes, seed)
        return samples[:n_samples] if self.options["mc_dropout_samples"] > 0 else samples

    def _state_info(self):
        info = {**Classifier._state_info(self), "history": self.history, "warm_started": self.warm_started}
        if self._constant_class is None:
            info["present_classes"] = self.present_classes.tolist()
        return info

    def _save_state(self, directory):
        if self._constant_class is None:
            self._save_module(directory)

    def _load_state(self, directory, info):
        self._restore_shape(info)
        self.history = info.get("history")
        self.warm_started = bool(info.get("warm_started", False))
        if self._constant_class is None:
            self.present_classes = np.asarray(info["present_classes"], dtype=bool)
            self._load_module(directory, self.options["n_members"], self.n_inputs, self.n_classes)
