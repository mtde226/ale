"""
GPU tests: run these on a machine with CUDA (they are skipped without it).

    python -m pytest tests/test_gpu.py -v

Tests marked multi_gpu need at least two GPUs.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from ale import Emulator, EmulatorComponent, ModelSpec, Output, OutputSet, Parameter, ParameterSet
from ale.algorithms import make_classifier, make_regressor

pytestmark = [
    pytest.mark.filterwarnings("ignore::ale.algorithms.EmulatorWarning"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]
multi_gpu = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                               reason="needs two or more CUDA GPUs")

INPUTS = ParameterSet([Parameter("mass", 0.5, 5.0, log_space=True), Parameter("age", 0.0, 1.0),
                       Parameter("network", categories=["pp", "cno"])])
OUTPUTS = OutputSet([Output("logL"), Output("R", log_space=True), Output("phase", categories=["MS", "RGB"])])


def tracks(n_runs, network="pp", start=0, seed=0, points=10):
    rng = np.random.default_rng(seed)
    mass = np.exp(rng.uniform(np.log(0.5), np.log(5.0), n_runs))
    age = np.tile(np.linspace(0.02, 0.98, points), n_runs)
    m = np.repeat(mass, points)
    phase = np.where(age < 0.5, "MS", "RGB").astype(object)
    shift = 0.0 if network == "pp" else 0.5
    return pd.DataFrame({"mass": m, "age": age, "network": network,
                         "logL": 3.5 * np.log10(m) + 2 * age + shift, "R": m ** 0.8 * np.exp(1.5 * age) * (1 + shift),
                         "phase": phase,
                         "run": [f"{network}-{i}" for i in np.repeat(np.arange(start, start + n_runs), points)]})


def nn(device, **options):
    return ModelSpec("neural_network", n_members=2,
                     options={"hidden": [64, 64], "max_epochs": 100, "device": device, **options})


def data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 3))
    Y = np.column_stack([np.sin(3 * X[:, 0]) + X[:, 1], X[:, 2] ** 2])
    return X, Y


class TestDevicePlacement:
    def test_regressor_on_gpu(self):
        X, Y = data()
        model = make_regressor("neural_network", n_members=2, max_epochs=50, device="cuda:0", random_state=0)
        model.fit(X, Y)
        assert next(model.module.parameters()).device.type == "cuda"
        mean, var = model.predict_moments(X[:10])
        assert mean.shape == (10, 2) and np.all(var >= 0)

    def test_classifier_on_gpu(self):
        X, _ = data()
        labels = (X[:, 0] > 0.5).astype(int)
        clf = make_classifier("neural_network", n_members=2, max_epochs=50, device="cuda:0", random_state=0)
        clf.fit(X, labels, 2)
        np.testing.assert_allclose(clf.predict_proba(X[:10]).sum(1), 1, rtol=1e-5)

    def test_gpu_matches_cpu_closely(self):
        X, Y = data()
        cpu = make_regressor("neural_network", n_members=1, max_epochs=40, device="cpu", random_state=0).fit(X, Y)
        gpu = make_regressor("neural_network", n_members=1, max_epochs=40, device="cuda:0", random_state=0).fit(X, Y)
        # same seeds; small float differences between devices are expected
        assert np.median(np.abs(cpu.predict(X) - gpu.predict(X))) < 0.05

    def test_mc_dropout_independent_of_batch_on_gpu(self):
        X, Y = data()
        model = make_regressor("neural_network", n_members=2, dropout=0.2, mc_dropout_samples=8, max_epochs=40,
                               device="cuda:0", random_state=0).fit(X, Y)
        alone, batch = model.predict_moments(X[:1]), model.predict_moments(X[:50])
        np.testing.assert_allclose(alone[0][0], batch[0][0], rtol=1e-4, atol=1e-5)

    def test_save_on_gpu_load_on_cpu(self, tmp_path):
        X, Y = data()
        model = make_regressor("neural_network", n_members=2, max_epochs=30, device="cuda:0", random_state=0).fit(X, Y)
        model.save(tmp_path / "m")
        from ale.algorithms import load_model
        loaded = load_model(tmp_path / "m")
        loaded.device_option = "cpu"
        assert loaded.predict(X[:5]).shape == (5, 2)


class TestComponentAndEmulator:
    def test_component_on_gpu(self):
        frame = tracks(60, seed=1)
        # 60 toy tracks: min_runs lowered so every class gets a regressor (the default is 100)
        component = EmulatorComponent(INPUTS.without("network"), OUTPUTS, regressor=nn("cuda:0"),
                                      classifier=nn("cuda:0"), min_runs=5, random_state=0)
        component.fit(frame[["mass", "age"]].to_numpy(float), frame[["logL", "R"]].to_numpy(float),
                      frame["run"].to_numpy(object), frame["phase"].to_numpy(object))
        assert component.status == "fitted"
        assert next(component.regressor_sets[0].regressor.module.parameters()).device.type == "cuda"

    def test_emulator_on_one_gpu_with_warm_start(self):
        em = Emulator(INPUTS, OUTPUTS, split_by=["network"], run_id="run", regressor=nn("auto"),
                      classifier=nn("auto"), devices=["cuda:0"], warm_start_epochs=20, random_state=0)
        em.add_data(pd.concat([tracks(60, "pp", seed=2), tracks(60, "cno", seed=3)]))
        em.train()
        em.add_data(tracks(20, "pp", start=100, seed=4))
        em.train(warm_start=True)
        assert all(em.components[0].warm_started.values())
        p = em.predict(tracks(3, "cno", start=900, seed=5))
        assert p.has_regressor.all()

    @multi_gpu
    def test_processes_on_two_gpus(self):
        em = Emulator(INPUTS, OUTPUTS, split_by=["network"], run_id="run", regressor=nn("auto"),
                      classifier=nn("auto"), devices=["cuda:0", "cuda:1"], parallel="processes", random_state=0)
        em.add_data(pd.concat([tracks(60, "pp", seed=6), tracks(60, "cno", seed=7)]))
        em.train()
        assert set(em.components) == {0, 1}
        # components were trained in separate processes, one per GPU; the second went to cuda:1
        assert em.components[1].regressor_spec.options["device"] == "cuda:1"
        p = em.predict(tracks(3, "pp", start=900, seed=8))
        assert p.has_regressor.all()
