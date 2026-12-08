"""pytest suite for ale.emulator: data, splits, training, prediction and saving."""

import warnings

import numpy as np
import pandas as pd
import pytest

from ale import Emulator, EmulatorComponent, ModelSpec, Output, OutputSet, Parameter, ParameterSet
from ale.algorithms import EmulatorWarning

pytestmark = pytest.mark.filterwarnings("ignore::ale.algorithms.EmulatorWarning")

RF = ModelSpec("random_forest", options={"n_estimators": 30})
CLASSES = ("MS", "RGB", "post")

INPUTS = ParameterSet([
    Parameter("mass", 0.5, 5.0, log_space=True),
    Parameter("age", 0.0, 1.0),
    Parameter("network", categories=["pp", "cno", "hot"]),  # "hot" never appears in the data
])
OUTPUTS = OutputSet([Output("logL"), Output("R", log_space=True), Output("phase", categories=CLASSES)])


def tracks(n_runs, network="pp", start=0, seed=0, points=10):
    """Toy tracks: one mass per run, sampled at `points` ages; outputs shifted by network."""
    rng = np.random.default_rng(seed)
    mass = np.exp(rng.uniform(np.log(0.5), np.log(5.0), n_runs))
    age = np.tile(np.linspace(0.02, 0.98, points), n_runs)
    m = np.repeat(mass, points)
    phase = np.where(age < 0.45, "MS", np.where(age < 0.85, "RGB", "post")).astype(object)
    shift = 0.0 if network == "pp" else 0.5
    logL = 3.5 * np.log10(m) + np.where(phase == "RGB", 1.0 + age, age) + shift
    R = m ** 0.8 * np.where(phase == "RGB", 3.0 + 5 * age, 1.0 + 0.3 * age) * (1 + shift)
    logL[phase == "post"], R[phase == "post"] = np.nan, np.nan
    return pd.DataFrame({"mass": m, "age": age, "network": network, "logL": logL, "R": R, "phase": phase,
                         "run": [f"{network}-{i}" for i in np.repeat(np.arange(start, start + n_runs), points)]})


def make_emulator(**kwargs):
    options = dict(split_by=["network"], run_id="run", regressor=RF, classifier=RF, random_state=0)
    options.update(kwargs)
    return Emulator(INPUTS, OUTPUTS, **options)


@pytest.fixture(scope="module")
def trained():
    em = make_emulator()
    em.add_data(pd.concat([tracks(120, "pp", seed=1), tracks(120, "cno", seed=2)]))
    return em.train()


# ----------------------------------------------------------------------
# Construction
# ----------------------------------------------------------------------

class TestConstruction:
    def test_validation(self):
        with pytest.raises(ValueError, match="not an input"):
            make_emulator(split_by=["metallicity"])
        with pytest.raises(ValueError, match="categorical"):
            make_emulator(split_by=["mass"])
        with pytest.raises(ValueError, match="test_fraction"):
            make_emulator(test_fraction=1.2)
        with pytest.raises(ValueError, match="leave some runs"):
            make_emulator(test_fraction=0.5, validation_fraction=0.5)
        with pytest.raises(ValueError, match="parallel"):
            make_emulator(parallel="threads")
        with pytest.raises(ValueError, match="directly on the Emulator"):
            make_emulator(component_options={"random_state": 3})
        with pytest.raises(ValueError, match="clashes"):
            make_emulator(run_id="mass")
        with pytest.raises(ValueError, match="run_parameters"):
            make_emulator(run_parameters=["network"])  # a split_by input is not a component input

    def test_component_inputs(self):
        em = make_emulator()
        assert em.component_inputs.names == ("mass", "age")
        assert make_emulator(split_by=None).component_inputs.names == ("mass", "age", "network")


# ----------------------------------------------------------------------
# Data and roles
# ----------------------------------------------------------------------

class TestRoles:
    def test_cold_start_fractions(self):
        em = make_emulator()
        added = em.add_data(pd.concat([tracks(100, "pp", seed=1), tracks(100, "cno", seed=2)]))
        assert added == [{"combination": {"network": "pp"}, "training": 70, "validation": 15, "test": 15},
                         {"combination": {"network": "cno"}, "training": 70, "validation": 15, "test": 15}]
        assert em.combinations == [("pp",), ("cno",)] and em.run_parameters == ("mass",)

    def test_test_runs_are_spread_out(self):
        em = make_emulator()
        em.add_data(tracks(200, "pp", seed=3))
        frame = em._data.groupby("_run")["mass"].first()
        test = np.log(frame[[k for k, v in em.runs.items() if v["role"] == "test"]].to_numpy())
        # 30 test runs spread over log(mass): no gap far larger than an even spacing
        gaps = np.diff(np.sort(np.concatenate([[np.log(0.5)], test, [np.log(5.0)]])))
        assert gaps.max() < 4 * (np.log(10) / 30)

    def test_later_batches_keep_fractions_and_fill_gaps(self):
        em = make_emulator()
        em.add_data(tracks(100, "pp", seed=4))
        old_test = {k for k, v in em.runs.items() if v["role"] == "test"}
        added = em.add_data(tracks(40, "pp", start=100, seed=5))
        assert added[0] == {"combination": {"network": "pp"}, "training": 28, "validation": 6, "test": 6}
        counts = em.role_counts()[0]
        assert (counts["test"], counts["validation"]) == (21, 21)  # 15% of 140
        assert {k for k, v in em.runs.items() if v["role"] == "test" and v["batch"] == 0} == old_test
        # the new test runs are the new runs farthest from the existing test runs
        mass = em._data.groupby("_run")["mass"].first()
        u = lambda keys: np.log10(mass[list(keys)].to_numpy()) / np.log10(10)  # noqa: E731
        new = [k for k, v in em.runs.items() if v["batch"] == 1]
        new_test = [k for k in new if em.runs[k]["role"] == "test"]
        dist = {k: np.min(np.abs(u([k]) - u(old_test))) for k in new}
        assert min(dist[k] for k in new_test) >= np.median(list(dist.values()))

    def test_rounding_carried_over(self):
        em = make_emulator()
        for b in range(10):  # ten batches of 3 runs: per batch rounding alone would give no test runs
            em.add_data(tracks(3, "pp", start=3 * b, seed=b))
        counts = em.role_counts()[0]
        assert counts["test"] == round(0.15 * 30) and counts["validation"] == round(0.15 * 30)

    def test_custom_fractions(self):
        em = make_emulator(test_fraction=0.1, validation_fraction=0.2)
        em.add_data(tracks(100, "pp", seed=6))
        assert em.role_counts()[0] == {"combination": {"network": "pp"}, "training": 70, "validation": 20,
                                       "test": 10}

    def test_rejections(self):
        em = make_emulator()
        em.add_data(tracks(10, "pp", seed=7))
        with pytest.raises(ValueError, match="already added"):
            em.add_data(tracks(10, "pp", seed=7))
        doubled = pd.concat([tracks(2, "pp", start=50), tracks(2, "pp", start=50)])
        with pytest.raises(ValueError, match="duplicate"):
            em.add_data(doubled)
        with pytest.raises(ValueError, match="lacks columns"):
            em.add_data(tracks(2, "pp", start=60).drop(columns="R"))
        bad = tracks(2, "pp", start=70)
        bad["network"] = "solar"
        with pytest.raises(ValueError, match="Unknown values"):
            em.add_data(bad)
        mixed = tracks(1, "pp", start=80)
        mixed.loc[3, "network"] = "cno"
        with pytest.raises(ValueError, match="one combination"):
            em.add_data(mixed)

    def test_small_combination_warns(self):
        em = make_emulator()
        with pytest.warns(EmulatorWarning, match="only 2 run"):
            em.add_data(tracks(2, "pp", seed=8))
        assert em.role_counts()[0]["training"] == 2

    def test_without_run_ids(self):
        em = Emulator(INPUTS, OUTPUTS, split_by=["network"], regressor=RF, classifier=RF, random_state=0)
        frame = tracks(30, "pp", seed=9).drop(columns="run")
        em.add_data(frame)
        assert len(em.runs) == 300 and em.run_parameters == ("mass", "age")  # every row is a run
        with pytest.raises(ValueError, match="duplicate"):
            em.add_data(frame.iloc[:5])


# ----------------------------------------------------------------------
# Training and prediction
# ----------------------------------------------------------------------

class TestTraining:
    def test_one_component_per_combination(self, trained):
        assert set(trained.components) == {0, 1} and not trained.changed
        for c, component in trained.components.items():
            assert isinstance(component, EmulatorComponent) and component.status == "fitted"
            assert component.label == trained.combination_label(c)
            assert component.test_report["n_runs"] == 18

    def test_predict_routes_by_combination(self, trained):
        points = pd.DataFrame({"mass": [1.0, 1.0, 1.0], "age": [0.2, 0.2, 0.2], "network": ["pp", "cno", "hot"]})
        p = trained.predict(points)
        assert p.has_component.tolist() == [True, True, False]
        assert p.mean[1, 0] - p.mean[0, 0] == pytest.approx(0.5, abs=0.15)  # the cno shift in logL
        assert np.isnan(p.mean[2]).all() and p.class_index[2] == -1 and p.class_label[2] is None
        assert [c["network"] for c in p.combination] == ["pp", "cno", "hot"]

    def test_predict_matches_component(self, trained):
        points = tracks(5, "cno", start=900, seed=10)
        p = trained.predict(points)
        direct = trained.components[1].predict(points[["mass", "age"]].to_numpy(dtype=float))
        np.testing.assert_allclose(p.mean, direct.mean, equal_nan=True)
        np.testing.assert_allclose(p.std, direct.std, equal_nan=True)

    def test_predict_from_array_and_options(self, trained):
        array = np.array([[1.0, 0.2, "pp"], [2.0, 0.6, "cno"]], dtype=object)
        p = trained.predict(array, coverage=0.95, return_covariance=True)
        assert p.coverage == 0.95 and p.covariance.shape == (2, 2, 2)

    def test_only_changed(self, trained):
        em = make_emulator()
        em.add_data(pd.concat([tracks(40, "pp", seed=11), tracks(40, "cno", seed=12)]))
        em.train()
        pp, cno = em.components[0], em.components[1]
        em.add_data(tracks(10, "cno", start=500, seed=13))
        assert em.changed == {1}
        em.train()
        assert em.components[0] is pp and em.components[1] is not cno
        em.train(only_changed=False)
        assert em.components[0] is not pp

    def test_small_combination_trains_anyway(self):
        em = make_emulator()
        em.add_data(pd.concat([tracks(40, "pp", seed=14), tracks(5, "cno", seed=15)]))
        with pytest.warns(EmulatorWarning, match="trained anyway"):
            em.train()
        assert em.components[1].min_runs == 1 and em.components[1].status == "fitted"

    def test_warm_start(self):
        nn = ModelSpec("neural_network", n_members=2, options={"hidden": [16], "max_epochs": 60, "device": "cpu"})
        em = make_emulator(regressor=nn, classifier=nn, warm_start_epochs=15)
        em.add_data(tracks(40, "pp", seed=16))
        em.train()
        assert not any(em.components[0].warm_started.values())
        em.add_data(tracks(10, "pp", start=100, seed=17))
        em.train(warm_start=True)
        component = em.components[0]
        assert all(component.warm_started.values())
        assert component.regressor_sets[0].regressor.history["epochs"] <= 15
        em.add_data(tracks(10, "pp", start=200, seed=18))
        em.train(warm_start=False)  # full retrain
        assert not any(em.components[0].warm_started.values())

    def test_report(self, trained):
        r = trained.report()
        assert r["n_runs"] == 240 and r["batches"] == 1 and r["run_parameters"] == ["mass"]
        pp = r["combinations"][0]
        assert pp["combination"] == {"network": "pp"} and pp["trained"] and not pp["needs_training"]
        assert pp["runs"] == {"combination": {"network": "pp"}, "training": 84, "validation": 18, "test": 18}
        assert pp["test_report"]["n_runs"] == 18


@pytest.mark.slow
def test_process_backend_matches_sequential():
    data = pd.concat([tracks(30, "pp", seed=19), tracks(30, "cno", seed=20)])
    results = []
    for parallel in ("sequential", "processes"):
        em = make_emulator(parallel=parallel, devices=["cpu", "cpu"])
        em.add_data(data)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            em.train()
        results.append((em, caught))
    (seq, _), (proc, caught) = results
    points = tracks(5, "cno", start=900, seed=21)
    np.testing.assert_allclose(seq.predict(points).mean, proc.predict(points).mean, equal_nan=True)
    assert any("[{'network': " in str(w.message) for w in caught)  # warnings relayed from the workers


# ----------------------------------------------------------------------
# Likelihood building blocks
# ----------------------------------------------------------------------

class TestClassPredictions:
    def test_shapes_and_values(self, trained):
        points = tracks(4, "pp", start=900, seed=22)
        cp = trained.class_predictions(points, n_samples=10)
        n = len(points)
        assert cp.classes == CLASSES and cp.output_names == ("logL", "R")
        assert cp.probabilities.shape == (n, 3) and cp.mean.shape == (n, 3, 2) and cp.covariance.shape == (n, 3, 2, 2)
        component = trained.components[0]
        X = component.inputs.encode(points[["mass", "age"]].to_numpy(dtype=float))
        for k in (0, 1):
            rows = np.flatnonzero(cp.kept[:, k])
            if rows.size:
                m, s = component._transformed(k, X[rows])
                np.testing.assert_allclose(cp.mean[rows, k], m)
                np.testing.assert_allclose(np.diagonal(cp.covariance[rows, k], axis1=1, axis2=2), s ** 2)
        assert not cp.kept[:, 2].any()  # "post" has no regressor
        assert cp.samples.shape[1:] == (n, 3, 2)

    def test_cutoff_and_accepted(self, trained):
        component = trained.components[0]
        p = np.array([[0.6, 0.4 - 1e-8, 1e-8], [1.0, 0.0, 0.0], [0.5, 0.3, 0.2]])
        kept = component.kept_classes(p, 1e-6)
        np.testing.assert_array_equal(kept, [[True, True, False], [True, False, False], [True, True, True]])
        points = tracks(4, "pp", start=900, seed=22)
        only_ms = trained.class_predictions(points, accepted=["MS"])
        assert not only_ms.kept[:, 1].any() and not only_ms.kept[:, 2].any()

    def test_points_without_component(self, trained):
        points = pd.DataFrame({"mass": [1.0], "age": [0.2], "network": ["hot"]})
        cp = trained.class_predictions(points)
        assert not cp.has_component[0] and not cp.kept[0].any()


# ----------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------

class TestSave:
    def test_round_trip(self, trained, tmp_path):
        loaded = Emulator.load(trained.save(tmp_path / "em"))
        assert loaded.runs == trained.runs and loaded.combinations == trained.combinations
        assert loaded.run_parameters == trained.run_parameters
        pd.testing.assert_frame_equal(loaded._data, trained._data, check_dtype=False)
        points = tracks(5, "pp", start=900, seed=23)
        np.testing.assert_allclose(loaded.predict(points).mean, trained.predict(points).mean, equal_nan=True)

    def test_continue_after_loading(self, trained, tmp_path):
        loaded = Emulator.load(trained.save(tmp_path / "em2"))
        loaded.add_data(tracks(20, "pp", start=1000, seed=24))
        assert loaded.role_counts()[0]["test"] == round(0.15 * 140) and loaded.changed == {0}

    def test_untrained_round_trip(self, tmp_path):
        em = make_emulator()
        em.add_data(tracks(10, "pp", seed=25))
        loaded = Emulator.load(em.save(tmp_path / "raw"))
        assert loaded.components == {} and loaded.changed == {0} and loaded.n_rows == 100


# ----------------------------------------------------------------------
# One component (no split_by)
# ----------------------------------------------------------------------

def test_single_component_with_categorical_input():
    em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=RF, classifier=RF, random_state=0)
    em.add_data(pd.concat([tracks(60, "pp", seed=26), tracks(60, "cno", seed=27)]))
    em.train()
    assert set(em.components) == {0} and em.combinations == [()]
    points = pd.DataFrame({"mass": [1.0, 1.0], "age": [0.2, 0.2], "network": ["pp", "cno"]})
    p = em.predict(points)
    assert p.has_component.all() and p.mean[1, 0] - p.mean[0, 0] == pytest.approx(0.5, abs=0.2)


@pytest.mark.slow
def test_process_backend_warm_start():
    nn = ModelSpec("neural_network", n_members=2, options={"hidden": [16], "max_epochs": 40, "device": "cpu"})
    em = make_emulator(regressor=nn, classifier=nn, parallel="processes", devices=["cpu", "cpu"],
                       warm_start_epochs=10)
    em.add_data(pd.concat([tracks(30, "pp", seed=28), tracks(30, "cno", seed=29)]))
    em.train()
    em.add_data(pd.concat([tracks(10, "pp", start=100, seed=30), tracks(10, "cno", start=100, seed=31)]))
    em.train(warm_start=True)
    for component in em.components.values():
        assert all(component.warm_started.values())
        assert component.regressor_sets[0].regressor.history["epochs"] <= 10


# ----------------------------------------------------------------------
# Test scores by batch, and the class mixture
# ----------------------------------------------------------------------

class TestScoresByBatch:
    def test_core_and_later_batches(self):
        em = make_emulator()
        em.add_data(tracks(100, "pp", seed=40))
        em.train()
        core_runs = {k for k, v in em.runs.items() if v["role"] == "test"}
        em.add_data(tracks(40, "pp", start=100, seed=41))
        em.train()
        (core, later) = em.test_by_batch[0]
        assert core["core"] and core["batch"] == 0 and core["n_runs"] == len(core_runs) == 15
        assert not later["core"] and later["batch"] == 1 and later["n_runs"] == 6
        assert set(core["regression"]) == {"MS", "RGB"} and 0 <= core["accuracy"] <= 1
        # each matches evaluate on exactly those runs
        rows = em._data[em._data["_run"].isin(core_runs)]
        direct = em.components[0].evaluate(rows[["mass", "age"]].to_numpy(float), rows[["logL", "R"]].to_numpy(float),
                                           rows["phase"].to_numpy(object))
        assert direct["regression"] == core["regression"]
        assert em.report()["combinations"][0]["test_by_batch"][1]["n_runs"] == 6

    def test_round_trip(self, tmp_path):
        em = make_emulator()
        em.add_data(tracks(60, "pp", seed=42))
        em.train()
        loaded = Emulator.load(em.save(tmp_path / "batches"))
        assert loaded.test_by_batch[0][0]["regression"] == em.test_by_batch[0][0]["regression"]
        np.testing.assert_array_equal(loaded.test_by_batch[0][0]["confusion"], em.test_by_batch[0][0]["confusion"])


class TestMixture:
    def test_matches_definition(self, trained):
        points = tracks(6, "pp", start=900, seed=43)
        cp = trained.class_predictions(points, covariance=True)
        mix = trained.mixture(points, covariance=True)
        assert not mix.has_prediction[~cp.kept.any(1)].any()  # e.g. "post" rows: no class with a regressor
        for i in np.flatnonzero(cp.kept.any(1)):
            kept = np.flatnonzero(cp.kept[i])
            w = cp.probabilities[i, kept] / cp.probabilities[i, kept].sum()
            mu = cp.mean[i, kept]
            mean = w @ mu
            var = w @ cp.std[i, kept] ** 2 + w @ (mu - mean) ** 2
            np.testing.assert_allclose(mix.mean[i], mean)
            np.testing.assert_allclose(mix.std[i] ** 2, var)
            np.testing.assert_allclose(np.diag(mix.covariance[i]), var)
            assert mix.kept_probability[i] == pytest.approx(cp.probabilities[i, kept].sum())
        np.testing.assert_allclose(mix.weights.sum(1)[mix.has_prediction], 1)

    def test_one_class_has_no_between_variance(self, trained):
        points = pd.DataFrame({"mass": [1.0], "age": [0.1], "network": ["pp"]})  # deep in the MS
        cp = trained.class_predictions(points)
        mix = trained.mixture(points)
        assert cp.kept[0].sum() == 1 and mix.between_variance[0] == pytest.approx([0, 0])
        np.testing.assert_allclose(mix.std[0], cp.std[0, 0])

    def test_accepted_and_no_component(self, trained):
        points = pd.DataFrame({"mass": [1.0, 1.0, 1.0], "age": [0.95, 0.2, 0.2], "network": ["pp", "pp", "hot"]})
        mix = trained.mixture(points, accepted=["MS", "RGB"])
        # a "post" point: no accepted class is kept; a point without a component: nothing at all
        assert not mix.has_prediction[0] and mix.kept_probability[0] < 0.5
        assert mix.has_prediction[1] and mix.kept_probability[1] > 0.5
        assert not mix.has_prediction[2] and mix.kept_probability[2] == 0 and np.isnan(mix.mean[2]).all()
