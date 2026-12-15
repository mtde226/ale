"""pytest suite for ale.algorithms (regressors, classifiers, ensembles, calibration)."""

import json
import math
import warnings

import numpy as np
import pytest
import torch

from ale.algorithms import (
    CLASSIFIERS, ONE_SIGMA_COVERAGE, REGRESSORS, Calibration, EmulatorWarning, ProbabilityCalibration,
    TemperatureScaling, Ensemble, load_model, make_classifier,
    make_regressor, mixture_moments, mutual_information, predictive_entropy, resolve_device,
)
from ale.algorithms.base import Classifier, _bootstrap_rows, group_validation_split

pytestmark = pytest.mark.filterwarnings("ignore::ale.algorithms.EmulatorWarning")


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------

def _truth(X):
    return np.column_stack([np.sin(4 * X[:, 0]) + X[:, 1] ** 2, X[:, 2] * X[:, 0]])


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(300, 3))
    F = _truth(X)
    mu, sd = F.mean(0), F.std(0)
    Xt = rng.uniform(size=(200, 3))
    return {"X": X, "Y": (F - mu) / sd, "Xt": Xt, "Yt": (_truth(Xt) - mu) / sd,
            "groups": np.repeat(np.arange(60), 5)}


def _labels(X):
    return (X[:, 0] + X[:, 1] > 1).astype(int) + 2 * (X[:, 2] > 0.7).astype(int)


# Small, fast settings for each regressor, and the test RMSE each must reach
FAST = {
    "neural_network": ({"max_epochs": 600, "n_members": 3, "patience": 50, "dropout": 0.0}, 0.12),  # plain ensemble
    "random_forest": ({"n_estimators": 60}, 0.15),
    "gaussian_process": ({"n_restarts_optimizer": 0}, 0.02),
    "gradient_boosting": ({"max_iter": 200}, 0.15),
    "rbf": ({}, 0.05),
    "sparse_gp": ({"epochs": 80, "num_inducing": 64}, 0.15),
}


@pytest.fixture(scope="module")
def fitted(data):
    """One fitted model per registered regressor, shared by the tests below."""
    models = {}
    for name, (options, _) in FAST.items():
        models[name] = make_regressor(name, random_state=0, **options).fit(data["X"], data["Y"], groups=data["groups"])
    return models


# ----------------------------------------------------------------------
# Registry and construction
# ----------------------------------------------------------------------

class TestRegistry:
    def test_all_registered(self):
        assert set(REGRESSORS) == set(FAST)
        assert set(CLASSIFIERS) == {"neural_network", "random_forest", "gradient_boosting", "gaussian_process"}

    def test_unknown_name(self):
        with pytest.raises(ValueError, match="Unknown regressor"):
            make_regressor("svm")
        with pytest.raises(ValueError, match="Unknown classifier"):
            make_classifier("svm")

    def test_ensemble_wrapping(self):
        assert isinstance(make_regressor("random_forest", n_members=3, n_estimators=5), Ensemble)
        nn = make_regressor("neural_network", n_members=4)
        assert not isinstance(nn, Ensemble) and nn.options["n_members"] == 4

    def test_deterministic_ensembles_need_bootstrap(self):
        for name in ("gaussian_process", "gradient_boosting", "rbf"):
            with pytest.raises(ValueError, match="bootstrap=True"):
                make_regressor(name, n_members=3)
        with pytest.raises(ValueError, match="bootstrap"):
            make_regressor("neural_network", n_members=3, bootstrap=True)

    def test_ensemble_needs_two_members(self):
        with pytest.raises(ValueError, match="at least 2"):
            Ensemble(lambda s: make_regressor("random_forest", random_state=s), n_members=1)

    @pytest.mark.parametrize("name", ["random_forest", "gradient_boosting", "rbf", "sparse_gp"])
    def test_construction_warnings(self, name):
        with pytest.warns(EmulatorWarning):
            make_regressor(name)

    def test_gp_size_warning(self, data):
        with pytest.warns(EmulatorWarning, match="max_points"):
            make_regressor("gaussian_process", max_points=50, n_restarts_optimizer=0).fit(data["X"][:80], data["Y"][:80])

    def test_rbf_size_warning(self, data):
        with pytest.warns(EmulatorWarning, match="neighbors"):
            make_regressor("rbf", max_points=50).fit(data["X"][:80], data["Y"][:80])

    def test_neural_option_checks(self):
        with pytest.raises(ValueError, match="needs dropout > 0"):
            make_regressor("neural_network", dropout=0.0, mc_dropout_samples=10)
        with pytest.raises(ValueError, match="activation"):
            make_regressor("neural_network", activation="sigmoid")
        with pytest.raises(ValueError, match="n_members"):
            make_regressor("neural_network", n_members=0)


class TestInputChecks:
    def test_shape_mismatch(self, data):
        with pytest.raises(ValueError, match="rows"):
            make_regressor("rbf").fit(data["X"], data["Y"][:10])

    def test_non_finite_inputs(self, data):
        X = data["X"].copy()
        X[0, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            make_regressor("rbf").fit(X, data["Y"])

    def test_output_with_no_targets(self, data):
        Y = data["Y"].copy()
        Y[:, 1] = np.nan
        with pytest.raises(ValueError, match="at least one non-missing"):
            make_regressor("rbf").fit(data["X"], Y)

    def test_predict_before_fit_and_wrong_columns(self, fitted):
        with pytest.raises(RuntimeError, match="not been fitted"):
            make_regressor("rbf").predict(np.zeros((2, 3)))
        with pytest.raises(ValueError, match="columns"):
            fitted["rbf"].predict(np.zeros((2, 4)))


# ----------------------------------------------------------------------
# Regressors
# ----------------------------------------------------------------------

@pytest.mark.parametrize("name", list(FAST))
class TestRegressors:
    def test_accuracy(self, name, fitted, data):
        mean = fitted[name].predict(data["Xt"])
        rmse = np.sqrt(np.mean((mean - data["Yt"]) ** 2, axis=0))
        assert mean.shape == data["Yt"].shape
        assert np.all(rmse < FAST[name][1]), rmse

    def test_moments_and_samples(self, name, fitted, data):
        model = fitted[name]
        mean, var = model.predict_moments(data["Xt"][:20])
        assert mean.shape == var.shape == (20, 2) and np.all(var >= 0)
        samples = model.predict_samples(data["Xt"][:20], n_samples=12, rng=0)
        assert samples.ndim == 3 and samples.shape[1:] == (20, 2)
        if model.has_uncertainty:
            assert np.all(var.mean(axis=0) > 0)
        else:
            np.testing.assert_array_equal(var, 0)

    def test_save_load_round_trip(self, name, fitted, data, tmp_path):
        model = fitted[name]
        loaded = load_model(model.save(tmp_path / name))
        np.testing.assert_allclose(loaded.predict(data["Xt"]), model.predict(data["Xt"]), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(loaded.predict_moments(data["Xt"])[1], model.predict_moments(data["Xt"])[1],
                                   rtol=1e-4, atol=1e-8)

    def test_missing_targets(self, name, data):
        Y = data["Y"].copy()
        Y[::3, 1] = np.nan  # a third of output 1 missing
        options = FAST[name][0]
        model = make_regressor(name, random_state=0, **options).fit(data["X"], Y, groups=data["groups"])
        rmse = np.sqrt(np.mean((model.predict(data["Xt"]) - data["Yt"]) ** 2, axis=0))
        assert np.all(np.isfinite(rmse)) and np.all(rmse < 2 * FAST[name][1] + 0.05)

    def test_reproducible(self, name, data):
        if name in ("gaussian_process", "sparse_gp"):
            pytest.skip("covered by the fitted fixture; slow to refit twice")
        options = FAST[name][0]
        a = make_regressor(name, random_state=3, **options).fit(data["X"], data["Y"], groups=data["groups"])
        b = make_regressor(name, random_state=3, **options).fit(data["X"], data["Y"], groups=data["groups"])
        np.testing.assert_allclose(a.predict(data["Xt"]), b.predict(data["Xt"]), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("name", ["neural_network", "gaussian_process", "sparse_gp"])
def test_uncertainty_grows_away_from_data(name, fitted, data):
    near = fitted[name].predict_moments(data["Xt"][:50])[1].mean()
    far = fitted[name].predict_moments(np.full((5, 3), 2.5))[1].mean()  # well outside the unit box
    assert far > 10 * near


# ----------------------------------------------------------------------
# Neural networks
# ----------------------------------------------------------------------

class TestNeuralNetwork:
    def test_device_resolution(self):
        assert resolve_device("cpu").type == "cpu"
        assert resolve_device("auto").type == ("cuda" if torch.cuda.is_available() else "cpu")
        if not torch.cuda.is_available():
            with pytest.raises(RuntimeError, match="no CUDA GPU"):
                resolve_device("cuda:0")

    def test_per_output_layout_by_default(self, fitted):
        nn = fitted["neural_network"]
        assert not nn.single_network
        assert nn.module.weights[0].shape[0] == 3 * 2  # members x outputs networks
        assert nn.module.weights[-1].shape[-1] == 1

    def test_single_network_layout(self, data):
        nn = make_regressor("neural_network", single_network=True, n_members=2, max_epochs=150,
                            random_state=0).fit(data["X"], data["Y"])
        assert nn.module.weights[0].shape[0] == 2 and nn.module.weights[-1].shape[-1] == 2
        assert nn.predict(data["Xt"]).shape == (200, 2)

    def test_members_differ(self, fitted, data):
        samples = fitted["neural_network"].predict_samples(data["Xt"][:10])
        assert samples.shape == (3, 10, 2) and not np.allclose(samples[0], samples[1])

    def test_mc_dropout(self, data):
        nn = make_regressor("neural_network", dropout=0.1, mc_dropout_samples=10, n_members=2, max_epochs=150,
                            random_state=0).fit(data["X"], data["Y"])
        assert nn.predict_samples(data["Xt"][:5], n_samples=30, rng=1).shape == (30, 5, 2)
        a = nn.predict_moments(data["Xt"][:5])
        b = nn.predict_moments(data["Xt"][:5])
        np.testing.assert_allclose(a[0], b[0])  # MC predictions are seeded, so repeatable
        assert np.all(a[1] > 0)

    def test_mc_dropout_independent_of_batch(self, data):
        # a point's prediction must not depend on which other points share its batch (needed for MCMC)
        nn = make_regressor("neural_network", dropout=0.2, mc_dropout_samples=8, n_members=2, max_epochs=60,
                            random_state=0).fit(data["X"], data["Y"])
        X = data["Xt"][:20]
        alone = [nn.predict_moments(X[i:i + 1]) for i in range(3)]
        batch = nn.predict_moments(X)
        order = np.random.default_rng(0).permutation(20)
        shuffled = nn.predict_moments(X[order])
        position = np.argsort(order)
        for i in range(3):
            np.testing.assert_allclose(alone[i][0][0], batch[0][i], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(alone[i][1][0], batch[1][i], rtol=1e-4, atol=1e-7)
            np.testing.assert_allclose(shuffled[0][position[i]], batch[0][i], rtol=1e-5, atol=1e-6)

    def test_mc_dropout_classifier_independent_of_batch(self, data):
        labels = _labels(data["X"])
        clf = make_classifier("neural_network", dropout=0.2, mc_dropout_samples=8, n_members=2, max_epochs=60,
                              random_state=0).fit(data["X"], labels, 4)
        X = data["Xt"][:20]
        np.testing.assert_allclose(clf.predict_proba(X[:1])[0], clf.predict_proba(X)[0], rtol=1e-5, atol=1e-7)
        a = clf.predict_proba_samples(X[:1], rng=3)
        b = clf.predict_proba_samples(X, rng=3)
        np.testing.assert_allclose(a[:, 0], b[:, 0], rtol=1e-5, atol=1e-7)

    def test_default_is_deep_ensemble_with_mc_dropout(self, data):
        from ale.component import ModelSpec  # the route components and the Emulator use
        spec = ModelSpec("neural_network")
        for model in (spec.build_regressor(), spec.build_classifier()):
            assert model.options["n_members"] == 30 and model.options["dropout"] == 0.2
            assert model.options["mc_dropout_samples"] == 20
        # turning dropout off turns MC dropout off with it
        assert make_regressor("neural_network", dropout=0.0).options["mc_dropout_samples"] == 0
        nn = make_regressor("neural_network", n_members=2, max_epochs=20, random_state=0).fit(data["X"], data["Y"])
        assert nn.predict_samples(data["Xt"][:4], n_samples=40).shape == (40, 4, 2)  # 2 members x 20 passes

    def test_single_member_without_dropout_has_no_uncertainty(self, data):
        nn = make_regressor("neural_network", n_members=1, dropout=0.0, max_epochs=50, random_state=0)
        assert not nn.has_uncertainty
        nn.fit(data["X"], data["Y"])
        np.testing.assert_array_equal(nn.predict_moments(data["Xt"][:5])[1], 0)

    def test_early_stopping_history(self, fitted):
        history = fitted["neural_network"].history
        assert 1 <= history["epochs"] <= 600 and len(history["best_validation_loss"]) == 6

    def test_given_validation_data_is_used(self, data):
        nn = make_regressor("neural_network", n_members=1, max_epochs=40, random_state=0)
        nn.fit(data["X"], data["Y"], X_val=data["Xt"], Y_val=data["Yt"])
        assert len(nn.history["best_validation_loss"]) == 2

    def test_tiny_data_warns_and_uses_training_loss(self):
        X, Y = np.random.default_rng(0).uniform(size=(6, 2)), np.zeros((6, 1))
        with pytest.warns(EmulatorWarning, match="validation split"):
            make_regressor("neural_network", n_members=1, max_epochs=5).fit(X, Y, groups=np.arange(6) // 3)


# ----------------------------------------------------------------------
# Ensembles and uncertainty helpers
# ----------------------------------------------------------------------

class TestEnsembles:
    def test_mixture_moments(self):
        means = np.array([[0.0], [2.0]])
        variances = np.array([[1.0], [3.0]])
        mean, var = mixture_moments(means, variances)
        assert mean[0] == 1.0 and var[0] == pytest.approx(2.0 + 1.0)

    def test_bootstrap_draws_whole_groups(self):
        groups = np.repeat([10, 20, 30], [2, 3, 4])
        rows = _bootstrap_rows(9, groups, np.random.default_rng(0))
        drawn = groups[rows]
        for g in np.unique(drawn):
            assert np.sum(drawn == g) % np.sum(groups == g) == 0

    def test_bootstrap_ensemble_of_deterministic_algorithm(self, data):
        ens = make_regressor("rbf", n_members=4, bootstrap=True, random_state=0)
        ens.fit(data["X"], data["Y"], groups=data["groups"])
        var = ens.predict_moments(data["Xt"])[1]
        assert np.all(var.mean(axis=0) > 0)
        assert ens.predict_samples(data["Xt"][:5], n_samples=8).shape == (8, 5, 2)

    def test_ensemble_save_load(self, data, tmp_path):
        ens = make_regressor("random_forest", n_members=2, n_estimators=10, random_state=0)
        ens.fit(data["X"], data["Y"])
        loaded = load_model(ens.save(tmp_path / "ens"))
        np.testing.assert_allclose(loaded.predict(data["Xt"]), ens.predict(data["Xt"]))

    def test_group_validation_split(self):
        groups = np.repeat(np.arange(20), 3)
        train, val = group_validation_split(60, groups, 0.2, np.random.default_rng(0))
        assert set(groups[train]).isdisjoint(groups[val]) and len(set(groups[val])) == 4
        assert group_validation_split(6, np.arange(6) // 3, 0.2, np.random.default_rng(0)) is None


class TestCalibration:
    @pytest.mark.parametrize("method", ["quantile", "rms"])
    def test_recovers_scale(self, method):
        rng = np.random.default_rng(0)
        true_sigma = np.array([0.1, 0.5])
        mean = np.zeros((20_000, 2))
        Y = rng.normal(0, true_sigma, (20_000, 2))
        cal = Calibration.fit(mean, np.broadcast_to(true_sigma / 2, Y.shape), Y, method=method)
        np.testing.assert_allclose(cal.factors, [2.0, 2.0], rtol=0.03)  # predicted std too small by 2
        np.testing.assert_allclose(cal.apply(np.array([0.05, 0.25])), true_sigma, rtol=0.03)

    def test_quantile_is_default(self):
        assert Calibration.fit(np.zeros((3, 1)), np.ones((3, 1)), np.ones((3, 1))).method == "quantile"

    def test_quantile_resists_heavy_tails(self):
        # 95% of errors have std 1, 5% have std 10: RMS is dragged up, the quantile is not
        rng = np.random.default_rng(1)
        n = 20_000
        Y = rng.normal(0, np.where(rng.random(n) < 0.05, 10.0, 1.0))[:, None]
        mean, std = np.zeros((n, 1)), np.ones((n, 1))
        quantile = Calibration.fit(mean, std, Y)
        rms = Calibration.fit(mean, std, Y, method="rms")
        assert 1.0 < quantile.factors[0] < 1.15 and rms.factors[0] > 2.3
        within = np.mean(np.abs(Y[:, 0]) <= quantile.apply(std)[:, 0])
        assert within == pytest.approx(ONE_SIGMA_COVERAGE, abs=0.01)

    def test_coverage_option(self):
        rng = np.random.default_rng(2)
        Y = rng.normal(0, 3.0, (20_000, 1))
        cal = Calibration.fit(np.zeros_like(Y), np.ones_like(Y), Y, coverage=0.95)
        assert cal.factors[0] == pytest.approx(3.0, rel=0.03) and cal.coverage == 0.95

    def test_bad_arguments(self):
        with pytest.raises(ValueError, match="method"):
            Calibration.fit(np.zeros((3, 1)), np.ones((3, 1)), np.ones((3, 1)), method="median")
        with pytest.raises(ValueError, match="coverage"):
            Calibration(np.ones(1), coverage=1.0)
        with pytest.raises(ValueError, match="all zero"):
            Calibration.fit(np.zeros((3, 1)), np.ones((3, 1)), np.zeros((3, 1)))

    def test_ignores_missing_targets(self):
        Y = np.array([[1.0], [np.nan], [-1.0]])
        cal = Calibration.fit(np.zeros((3, 1)), np.ones((3, 1)), Y, method="rms")
        assert cal.factors[0] == pytest.approx(1.0)

    def test_needs_uncertainty(self):
        with pytest.raises(ValueError, match="non-zero predicted std"):
            Calibration.fit(np.zeros((3, 1)), np.zeros((3, 1)), np.ones((3, 1)))

    def test_serialises(self):
        cal = Calibration(np.array([1.5, 0.7]), method="rms", coverage=0.9)
        back = Calibration.from_dict(cal.to_dict())
        np.testing.assert_array_equal(back.factors, cal.factors)
        assert (back.method, back.coverage) == ("rms", 0.9)

    def test_calibrating_a_real_model(self, fitted, data):
        model = fitted["random_forest"]
        # calibrate on half of the test set, check on the other half
        mv, vv = model.predict_moments(data["Xt"][:100])
        mt, vt = model.predict_moments(data["Xt"][100:])
        rms = Calibration.fit(mv, np.sqrt(vv), data["Yt"][:100], method="rms")
        z = (data["Yt"][100:] - mt) / rms.apply(np.sqrt(vt))
        assert np.all(np.abs(np.sqrt(np.mean(z ** 2, axis=0)) - 1) < 0.35)
        quantile = Calibration.fit(mv, np.sqrt(vv), data["Yt"][:100])
        z = (data["Yt"][100:] - mt) / quantile.apply(np.sqrt(vt))
        assert np.all(np.abs(np.mean(np.abs(z) <= 1, axis=0) - ONE_SIGMA_COVERAGE) < 0.15)


class TestTemperatureScaling:
    def _overconfident(self, n=5000, seed=0):
        # true probabilities p; the model reports p sharpened by T = 3
        rng = np.random.default_rng(seed)
        logits = rng.normal(0, 1, (n, 3))
        p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        labels = np.array([rng.choice(3, p=row) for row in p])
        reported = TemperatureScaling(1 / 3).apply(p)
        return reported, labels

    def test_recovers_temperature(self):
        reported, labels = self._overconfident()
        assert TemperatureScaling.fit(reported, labels).temperature == pytest.approx(3.0, rel=0.1)

    def test_keeps_argmax_and_zeros(self):
        p = np.array([[0.7, 0.3, 0.0], [0.1, 0.2, 0.7]])
        q = TemperatureScaling(2.5).apply(p)
        np.testing.assert_array_equal(q.argmax(1), p.argmax(1))
        assert q[0, 2] == 0 and np.allclose(q.sum(1), 1)
        assert q[0, 0] < 0.7  # softened

    def test_identity_and_serialises(self):
        p = np.array([[0.2, 0.8]])
        assert TemperatureScaling().apply(p) is not None
        np.testing.assert_allclose(TemperatureScaling().apply(p), p)
        assert TemperatureScaling.from_dict(TemperatureScaling(1.7).to_dict()).temperature == 1.7
        with pytest.raises(ValueError):
            TemperatureScaling(0)
        with pytest.raises(ValueError):
            TemperatureScaling.fit(np.empty((0, 2)), np.empty(0, int))


# ----------------------------------------------------------------------
# Classifiers
# ----------------------------------------------------------------------

CLASSIFIER_FAST = {
    "neural_network": {"max_epochs": 200, "n_members": 3, "patience": 30},
    "random_forest": {"n_estimators": 60},
    "gradient_boosting": {"max_iter": 100},
    "gaussian_process": {},
}


@pytest.fixture(scope="module")
def fitted_classifiers(data):
    labels = _labels(data["X"])
    return {name: make_classifier(name, random_state=0, **opts).fit(data["X"], labels, 5, groups=data["groups"])
            for name, opts in CLASSIFIER_FAST.items()}


@pytest.mark.parametrize("name", list(CLASSIFIER_FAST))
class TestClassifiers:
    def test_accuracy_and_probabilities(self, name, fitted_classifiers, data):
        clf = fitted_classifiers[name]
        proba = clf.predict_proba(data["Xt"])
        assert proba.shape == (200, 5)  # 5 classes, class 4 never seen
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(proba[:, 4], 0.0)
        assert (clf.predict(data["Xt"]) == _labels(data["Xt"])).mean() > 0.85

    def test_uncertainty(self, name, fitted_classifiers, data):
        result = fitted_classifiers[name].uncertainty(data["Xt"][:30])
        assert result["probabilities"].shape == (30, 5) and np.all(result["entropy"] >= 0)
        if name in ("neural_network", "random_forest"):
            assert np.all(result["mutual_information"] >= 0)

    def test_save_load(self, name, fitted_classifiers, data, tmp_path):
        clf = fitted_classifiers[name]
        loaded = load_model(clf.save(tmp_path / name))
        np.testing.assert_allclose(loaded.predict_proba(data["Xt"]), clf.predict_proba(data["Xt"]), atol=1e-6)


class TestClassifierBehaviour:
    def test_single_class_is_constant(self, data, tmp_path):
        with pytest.warns(EmulatorWarning, match="Only class 1"):
            clf = make_classifier("random_forest", n_estimators=5).fit(data["X"], np.ones(300, dtype=int), 3)
        np.testing.assert_array_equal(clf.predict(data["Xt"][:4]), 1)
        loaded = load_model(clf.save(tmp_path / "const"))
        np.testing.assert_array_equal(loaded.predict_proba(data["Xt"][:2]), [[0, 1, 0], [0, 1, 0]])

    def test_label_checks(self, data):
        with pytest.raises(ValueError, match="integer"):
            make_classifier("random_forest").fit(data["X"], np.zeros(300), 2)
        with pytest.raises(ValueError, match=r"in \[0, 2\)"):
            make_classifier("random_forest").fit(data["X"], np.full(300, 2), 2)

    def test_balanced_weights(self):
        weights = Classifier._balanced_weights(np.array([0, 0, 0, 1]), 3)
        np.testing.assert_allclose(weights, [4 / 6, 2.0, 0.0])

    def test_bootstrap_ensemble_classifier(self, data):
        ens = make_classifier("gradient_boosting", n_members=3, bootstrap=True, max_iter=50, random_state=0)
        ens.fit(data["X"], _labels(data["X"]), 4, groups=data["groups"])
        assert ens.predict_proba_samples(data["Xt"][:6]).shape == (3, 6, 4)

    def test_entropy_and_mutual_information(self):
        assert predictive_entropy(np.array([0.25] * 4)) == pytest.approx(math.log(4))
        agree = np.tile([[0.7, 0.3]], (5, 1, 1))
        np.testing.assert_allclose(mutual_information(agree), 0.0, atol=1e-12)
        disagree = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
        assert mutual_information(disagree)[0] == pytest.approx(math.log(2))


class TestProbabilityCalibration:
    @staticmethod
    def _ece(p, labels, bins=10):
        conf, correct = p.max(1), (p.argmax(1) == labels)
        edges = np.linspace(0, 1, bins + 1)
        total = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            inside = (conf > lo) & (conf <= hi)
            if inside.any():
                total += inside.mean() * abs(correct[inside].mean() - conf[inside].mean())
        return total

    def _distorted(self, n=20_000, seed=0):
        # true probabilities p; the classifier reports them sharpened (overconfident)
        rng = np.random.default_rng(seed)
        logits = rng.normal(0, 1.5, (n, 3))
        p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        labels = np.array([rng.choice(3, p=row) for row in p])
        reported = p ** 3 / (p ** 3).sum(1, keepdims=True)
        return reported, labels

    @pytest.mark.parametrize("method", ["platt", "isotonic"])
    def test_improves_calibration(self, method):
        p, labels = self._distorted()
        cal = ProbabilityCalibration.fit(p[:10_000], labels[:10_000], method)
        q = cal.apply(p[10_000:])
        assert self._ece(q, labels[10_000:]) < 0.5 * self._ece(p[10_000:], labels[10_000:])
        np.testing.assert_allclose(q.sum(1), 1)

    def test_zero_probabilities_stay_zero(self):
        p = np.array([[0.7, 0.3, 0.0], [0.2, 0.8, 0.0], [0.6, 0.4, 0.0], [0.1, 0.9, 0.0]])
        q = ProbabilityCalibration.fit(p, np.array([0, 1, 0, 1]), "platt").apply(p)
        assert np.all(q[:, 2] == 0) and np.allclose(q.sum(1), 1)

    def test_class_without_positives_is_identity(self):
        p = np.array([[0.7, 0.3], [0.6, 0.4], [0.8, 0.2]])
        cal = ProbabilityCalibration.fit(p, np.zeros(3, int), "isotonic")
        assert cal.maps == [None, None]
        np.testing.assert_allclose(cal.apply(p), p)

    def test_leading_dimensions(self):
        p, labels = self._distorted(2000)
        cal = ProbabilityCalibration.fit(p, labels, "platt")
        samples = np.stack([p[:5], p[5:10]])            # (2, 5, 3), like dropout samples
        np.testing.assert_allclose(cal.apply(samples)[1], cal.apply(p[5:10]))

    def test_serialises_and_validates(self):
        p, labels = self._distorted(2000)
        for method in ("platt", "isotonic"):
            cal = ProbabilityCalibration.fit(p, labels, method)
            back = ProbabilityCalibration.from_dict(json.loads(json.dumps(cal.to_dict())))
            np.testing.assert_allclose(back.apply(p[:50]), cal.apply(p[:50]))
        with pytest.raises(ValueError, match="method"):
            ProbabilityCalibration.fit(p, labels, "beta")
        with pytest.raises(ValueError):
            ProbabilityCalibration.fit(np.empty((0, 3)), np.empty(0, int))


def test_unseeded_network_predictions_repeat(data):
    # without random_state a seed is drawn once and kept: one model repeats its MC-dropout predictions,
    # while two unseeded models still differ
    a = make_regressor("neural_network", n_members=2, hidden=[8], max_epochs=20, device="cpu")
    b = make_regressor("neural_network", n_members=2, hidden=[8], max_epochs=20, device="cpu")
    assert isinstance(a.random_state, int) and a.random_state != b.random_state
    a.fit(data["X"], data["Y"])
    first, second = a.predict_moments(data["Xt"][:5]), a.predict_moments(data["Xt"][:5])
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


# ----------------------------------------------------------------------
# Gaussian-process realisations: pathwise samples, coherent across points and calls
# ----------------------------------------------------------------------

@pytest.mark.parametrize("name", ["gaussian_process", "sparse_gp"])
class TestGPRealisations:
    def test_coherent_across_points(self, name, fitted, data):
        # each realisation is one fixed function: nearly identical inputs give nearly identical values
        x = data["Xt"][:1]
        pair = np.vstack([x, x + 1e-4])
        s = fitted[name].predict_samples(pair, 300, rng=0)
        for k in range(s.shape[2]):
            assert np.corrcoef(s[:, :, k].T)[0, 1] > 0.99

    def test_same_seed_same_functions_whatever_the_batch(self, name, fitted, data):
        model = fitted[name]
        points = data["Xt"][:10]
        alone = model.predict_samples(points, 50, rng=7)
        mixed = model.predict_samples(np.vstack([data["Xt"][150:190], points[::-1]]), 50, rng=7)[:, -10:][:, ::-1]
        sd = np.sqrt(model.predict_moments(points)[1])
        assert np.max(np.abs(alone - mixed) / sd) < 1e-2
        other = model.predict_samples(points, 50, rng=8)
        assert np.max(np.abs(alone - other) / sd) > 0.5           # another seed gives other functions

    def test_marginals_match_the_predictive_moments(self, name, fitted, data):
        model = fitted[name]
        points = data["Xt"][:60]
        mean, var = model.predict_moments(points)
        s = model.predict_samples(points, 3000, rng=1)
        assert np.median(np.abs(s.mean(axis=0) - mean) / np.sqrt(var)) < 0.05
        ratio = s.var(axis=0) / var
        assert 0.93 < np.median(ratio) < 1.07
        assert np.quantile(ratio, 0.05) > 0.85 and np.quantile(ratio, 0.95) < 1.15

    def test_samples_survive_save_and_load(self, name, fitted, data, tmp_path):
        model = fitted[name]
        loaded = load_model(model.save(tmp_path / name))
        np.testing.assert_allclose(loaded.predict_samples(data["Xt"][:15], 20, rng=3),
                                   model.predict_samples(data["Xt"][:15], 20, rng=3), rtol=1e-4, atol=1e-5)

    def test_n_features_option(self, name):
        options = {"device": "cpu"} if name == "sparse_gp" else {}
        assert make_regressor(name, n_features=64, **options).get_options()["n_features"] == 64
        with pytest.raises(ValueError, match="n_features"):
            make_regressor(name, n_features=0, **options)
