"""pytest suite for ale.component (one combination's classifier and regressor sets)."""

import json
import warnings

import numpy as np
import pytest

from ale.algorithms import Calibration, EmulatorWarning, ProbabilityCalibration
from ale.output import Output
from ale.output_set import OutputSet
from ale.parameter import Parameter
from ale.parameter_set import ParameterSet
from ale.component import ModelSpec, EmulatorComponent, ComponentPrediction

pytestmark = pytest.mark.filterwarnings("ignore::ale.algorithms.EmulatorWarning")

RF = ModelSpec("random_forest", options={"n_estimators": 40})
CLASSES = ("MS", "RGB", "post")


# ----------------------------------------------------------------------
# Synthetic "tracks": each run has a mass and is sampled at 10 ages
# ----------------------------------------------------------------------

INPUTS = ParameterSet([
    Parameter("mass", 0.5, 5.0, log_space=True),
    Parameter("age_frac", 0.0, 1.0),
])


def make_outputs(R_upper=None):
    return OutputSet([
        Output("logL"),
        Output("R", log_space=True, upper=R_upper),
        Output("phase", categories=CLASSES),
    ])


def _class_of(age):
    return np.where(age < 0.45, "MS", np.where(age < 0.85, "RGB", "post")).astype(object)


def _truth(values, labels):
    mass, age = values[:, 0], values[:, 1]
    logL = 3.5 * np.log10(mass) + np.where(labels == "RGB", 1.0 + age, age)
    R = mass ** 0.8 * np.where(labels == "RGB", 3.0 + 5 * age, 1.0 + 0.3 * age)
    return np.column_stack([logL, R])


def make_runs(n_runs, start=0, seed=0, points=10):
    """Returns (values, Y, labels, run_ids)."""
    rng = np.random.default_rng(seed)
    mass = np.exp(rng.uniform(np.log(0.5), np.log(5.0), n_runs))
    age = np.tile(np.linspace(0.02, 0.98, points), n_runs)
    values = np.column_stack([np.repeat(mass, points), age])
    labels = _class_of(age)
    run_ids = np.repeat(np.arange(start, start + n_runs), points)
    Y = _truth(values, labels)
    Y[labels == "post"] = np.nan  # the "post" class has no outputs (like failed runs)
    return values, Y, labels, run_ids


@pytest.fixture(scope="module")
def data():
    """(training, validation, test) runs: 150, 40 and 40 runs with disjoint run IDs."""
    return make_runs(150, 0, seed=1), make_runs(40, 1000, seed=2), make_runs(40, 2000, seed=3)


def shuffled_test_labels(data):
    """The same runs, but test labels shuffled so no classifier can reach a high accuracy on them."""
    train, val, (vt, Yt, labt, idst) = data
    return train, val, (vt, Yt, np.random.default_rng(0).permutation(labt), idst)


def fit_all(s, data, test=True):
    (v, Y, lab, ids), (vv, Yv, labv, idsv), (vt, Yt, labt, idst) = data
    if test:
        return s.fit(v, Y, ids, lab, vv, Yv, labv, idsv, vt, Yt, labt, idst)
    return s.fit(v, Y, ids, lab, vv, Yv, labv, idsv)


@pytest.fixture(scope="module")
def fitted(data):
    s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, label={"network": "pp"}, random_state=0)
    return fit_all(s, data)


# ----------------------------------------------------------------------
# ModelSpec
# ----------------------------------------------------------------------

class TestModelSpec:
    def test_coerce(self):
        assert ModelSpec.coerce("random_forest").name == "random_forest"
        assert ModelSpec.coerce({"name": "rbf", "n_members": 3, "bootstrap": True}).n_members == 3
        assert ModelSpec.coerce(RF) is RF
        with pytest.raises(TypeError):
            ModelSpec.coerce(3)

    def test_options_read_only_and_round_trip(self):
        spec = ModelSpec("neural_network", options={"hidden": [8], "max_epochs": 5})
        with pytest.raises(TypeError):
            spec.options["hidden"] = [16]
        assert ModelSpec.from_dict(spec.to_dict()) == spec

    def test_neural_default_members(self):
        assert ModelSpec("neural_network")._members() == 30
        assert ModelSpec("random_forest")._members() == 1
        assert ModelSpec("neural_network", n_members=2)._members() == 2

    def test_bad(self):
        with pytest.raises(ValueError):
            ModelSpec("")
        with pytest.raises(ValueError):
            ModelSpec("rbf", n_members=0)


# ----------------------------------------------------------------------
# Construction and validation
# ----------------------------------------------------------------------

class TestConstruction:
    def test_types(self):
        with pytest.raises(TypeError):
            EmulatorComponent(ParameterSet(), make_outputs())
        with pytest.raises(TypeError):
            EmulatorComponent(INPUTS, OutputSet())
        with pytest.raises(ValueError):
            EmulatorComponent(INPUTS, make_outputs(), min_runs=0)

    def test_bad_settings(self):
        with pytest.raises(ValueError, match="min_class_accuracy"):
            EmulatorComponent(INPUTS, make_outputs(), min_class_accuracy=1.5)
        with pytest.raises(ValueError, match="calibration"):
            EmulatorComponent(INPUTS, make_outputs(), calibration="median")
        with pytest.raises(ValueError, match="coverage"):
            EmulatorComponent(INPUTS, make_outputs(), coverages=0)
        with pytest.raises(ValueError, match="min_split_runs"):
            EmulatorComponent(INPUTS, make_outputs(), min_split_runs=1)

    def test_no_classifier_spec_without_class_output(self):
        s = EmulatorComponent(INPUTS, make_outputs().without("phase"), regressor=RF)
        assert s.classifier_spec is None and not s.has_classifier

    def test_unfitted(self):
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF)
        with pytest.raises(RuntimeError):
            s.predict(np.array([[1.0, 0.5]]))
        assert s.status == "unfitted" and "unfitted" in repr(s)
        with pytest.raises(RuntimeError):
            s.save("never")

    def test_fit_input_errors(self, data):
        (v, Y, lab, ids), (vv, Yv, labv, idsv), _ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF)
        with pytest.raises(ValueError, match="run_ids need one entry"):
            s.fit(v, Y, ids[:-1], lab)
        with pytest.raises(ValueError, match="labels"):
            s.fit(v, Y, ids, None)
        with pytest.raises(ValueError, match="shape"):
            s.fit(v, Y[:, :1], ids, lab)
        bad = lab.copy()
        bad[0] = "WD"
        with pytest.raises(ValueError):
            s.fit(v, Y, ids, bad)
        with pytest.raises(ValueError, match="training runs"):
            s.fit(v, Y, ids, lab, vv, Yv, labv, ids[: len(idsv)])


# ----------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------

class TestFit:
    def test_class_bookkeeping(self, fitted):
        assert fitted.class_runs == {"MS": 150, "RGB": 150, "post": 150}
        assert fitted.fitted_classes == ("MS", "RGB")
        assert fitted.skipped_classes == {}
        assert fitted.missing_classes == ()
        assert set(fitted.regressor_sets) == {0, 1}
        assert fitted.status == "fitted"

    def test_scalings_per_class(self, fitted):
        ms, rgb = fitted.regressor_sets[0], fitted.regressor_sets[1]
        assert ms.scalings[0].offset != rgb.scalings[0].offset
        assert ms.n_runs == 150 and ms.n_rows == 150 * 5

    def test_calibrated(self, fitted):
        for rset in fitted.regressor_sets.values():
            assert rset.calibration is not None
            assert np.all(rset.calibration.factors > 0)

    def test_min_runs_skips_and_warns(self, data):
        (v, Y, lab, ids), *_ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_runs=200)
        with pytest.warns(EmulatorWarning, match="fewer than min_runs"):
            s.fit(v, Y, ids, lab)
        assert s.fitted_classes == ()
        assert s.skipped_classes == {"MS": 150, "RGB": 150}
        p = s.predict(v[:5])
        assert not p.has_regressor.any() and np.isnan(p.mean).all()

    def test_min_runs_counts_runs_not_rows(self, data):
        (v, Y, lab, ids), *_ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_runs=151)
        s.fit(v, Y, ids, lab)  # 750 MS rows, but only 150 runs
        assert set(s.skipped_classes) == {"MS", "RGB"}

    def test_missing_class_reported(self, data):
        (v, Y, lab, ids), *_ = data
        keep = lab != "post"
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF)
        s.fit(v[keep], Y[keep], ids[keep], lab[keep])
        assert s.missing_classes == ("post",)
        assert np.all(s.predict(v).probabilities[:, 2] == 0)
        assert s.summary()["missing_classes"] == ["post"]

    def test_no_validation_warns_uncalibrated(self, data):
        (v, Y, lab, ids), *_ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF)
        with pytest.warns(EmulatorWarning, match="not calibrated"):
            s.fit(v, Y, ids, lab)
        assert all(r.calibration is None for r in s.regressor_sets.values())
        assert s.class_calibration is None

    def test_no_test_warns(self, data):
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF)
        with pytest.warns(EmulatorWarning, match="no test runs"):
            fit_all(s, data, test=False)
        assert s.test_report is None and s.classifier_test is None

    def test_no_uncertainty_warns(self, data):
        (v, Y, lab, ids), (vv, Yv, labv, idsv), _ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor="gradient_boosting", classifier=RF)
        with pytest.warns(EmulatorWarning, match="gives no uncertainty"):
            s.fit(v, Y, ids, lab, vv, Yv, labv, idsv)

    def test_without_class_output(self, data):
        (v, Y, lab, ids), (vv, Yv, labv, idsv), (vt, Yt, labt, _) = data
        ms, msv = lab == "MS", labv == "MS"
        outputs = make_outputs().without("phase")
        s = EmulatorComponent(INPUTS, outputs, regressor=RF).fit(v[ms], Y[ms], ids[ms], val_values=vv[msv],
                                                         val_Y=Yv[msv], val_run_ids=idsv[msv])
        p = s.predict(vt[labt == "MS"])
        assert p.class_label is None and p.has_regressor.all()
        assert set(s.evaluate(vt[labt == "MS"], Yt[labt == "MS"])["regression"]) == {"all"}

    def test_refit_resets(self, data):
        (v, Y, lab, ids), *_ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_runs=200)
        s.fit(v, Y, ids, lab)
        s.min_runs = 100
        s.fit(v, Y, ids, lab)
        assert s.skipped_classes == {}


# ----------------------------------------------------------------------
# Calibration choices and the validation split
# ----------------------------------------------------------------------

class TestCalibrationAndSplit:
    def test_quantile_is_default(self, fitted):
        assert all(r.calibration.method == "quantile" for r in fitted.regressor_sets.values())

    def test_rms_option(self, data):
        s = fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, calibration="rms",
                              random_state=0), data, test=False)
        assert all(r.calibration.method == "rms" for r in s.regressor_sets.values())

    def test_split_when_enough_runs(self, fitted):
        # 40 validation runs >= min_split_runs = 20
        assert fitted.classifier_split_validation
        assert all(r.split_validation for r in fitted.regressor_sets.values())

    def test_no_split_below_threshold(self, data):
        s = fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_split_runs=41,
                              random_state=0), data, test=False)
        assert not s.classifier_split_validation
        assert not any(r.split_validation for r in s.regressor_sets.values())

    def test_halves_are_whole_runs(self, fitted, data):
        _, (_, _, _, idsv), _ = data
        half = fitted._calibration_half(idsv)
        assert not set(idsv[half]) & set(idsv[~half])
        assert 10 <= len(set(idsv[half])) <= 30  # about half of the 40 validation runs

    def test_halves_stable_as_runs_are_added(self, fitted):
        before = np.arange(1000, 1040)
        after = np.concatenate([before, np.arange(5000, 5060)])
        np.testing.assert_array_equal(fitted._calibration_half(before), fitted._calibration_half(after)[:40])
        # the same in a new session: the hash does not depend on Python's per-process hash seed
        np.testing.assert_array_equal(fitted._calibration_half(np.array(["a", "b"])),
                                      fitted._calibration_half(np.array(["b", "a"]))[::-1])

    def test_calibration_uses_its_half(self, fitted, data):
        _, (vv, Yv, labv, idsv), _ = data
        half = fitted._calibration_half(idsv)
        rset = fitted.regressor_sets[1]
        rows = half & (labv == "RGB")
        mean, var = rset.regressor.predict_moments(fitted.inputs.encode(vv[rows]))
        expected = Calibration.fit(mean, np.sqrt(var), fitted.outputs.normalize(Yv[rows], rset.scalings))
        np.testing.assert_allclose(rset.calibration.factors, expected.factors)

    def test_coverage_on_calibration_half(self, fitted, data):
        # quantile calibration: 68.3% of the calibration-half errors lie within one calibrated std
        _, (vv, Yv, labv, idsv), _ = data
        half = fitted._calibration_half(idsv)
        cal = fitted.evaluate(vv[half], Yv[half], labv[half])["regression"]
        for cls in ("MS", "RGB"):
            for out in ("logL", "R"):
                assert cal[cls][out]["coverage_1sigma"] == pytest.approx(0.683, abs=0.04)

    def test_no_temperature_by_default(self, fitted, data):
        *_, (vt, *_rest) = data
        assert fitted.probability_calibration is None and fitted.class_calibration is None
        np.testing.assert_allclose(fitted.predict(vt).probabilities, fitted.predict(vt, calibrated=False).probabilities)

    def test_temperature_only_for_neural_networks(self):
        with pytest.raises(ValueError, match="neural-network classifiers only"):
            EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF,
                              probability_calibration="temperature")
        # without a classifier the option has nothing to do
        assert not EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=None,
                                     probability_calibration="temperature").probability_calibration


# ----------------------------------------------------------------------
# Test runs and the classifier gate
# ----------------------------------------------------------------------

class TestGate:
    def test_report_from_test_runs(self, fitted, data):
        *_, (vt, *_rest) = data
        report = fitted.test_report
        assert report["n_runs"] == 40 and report["n_rows"] == len(vt)
        assert set(report["regression"]) == {"MS", "RGB"}
        assert fitted.classifier_test["accuracy"] == report["accuracy"] > 0.9

    def test_balanced_accuracy(self, fitted):
        t = fitted.classifier_test
        assert set(t["recall"]) == set(CLASSES)
        assert t["balanced_accuracy"] == pytest.approx(np.mean(list(t["recall"].values())))

    def test_passes(self, data):
        s = fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_class_accuracy=0.8,
                              random_state=0), data)
        assert s.classifier_passed and s.status == "fitted" and s.classifier_test["passed"]

    def test_fails_and_skips_regressors(self, data):
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_class_accuracy=0.9, random_state=0)
        with pytest.warns(EmulatorWarning, match="below min_class_accuracy"):
            fit_all(s, shuffled_test_labels(data))
        assert s.classifier_passed is False and s.status == "classifier below threshold"
        assert s.regressor_sets == {} and s.test_report is None
        p = s.predict(data[2][0])  # the classifier still predicts (active learning improves it), no regression
        assert p.probabilities is not None and not p.has_regressor.any() and np.isnan(p.mean).all()
        (v, Y, lab, ids), *_ = data
        with pytest.raises(RuntimeError, match="below min_class_accuracy"):
            s.fit_regressors(v, Y, ids, lab)

    def test_needs_test_runs(self, data):
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_class_accuracy=0.8)
        with pytest.raises(ValueError, match="needs test runs"):
            fit_all(s, data, test=False)

    def test_staged(self, data):
        (v, Y, lab, ids), (vv, Yv, labv, idsv), (vt, Yt, labt, idst) = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_class_accuracy=0.8, random_state=0)
        s.fit_classifier(v, ids, lab, vv, labv, idsv)
        assert s.status == "classifier only"
        with pytest.raises(RuntimeError, match="test the classifier"):
            s.fit_regressors(v, Y, ids, lab, vv, Yv, labv, idsv)
        assert s.test_classifier(vt, labt, idst)["passed"]
        s.fit_regressors(v, Y, ids, lab, vv, Yv, labv, idsv)
        report = s.test(vt, Yt, labt, idst)
        assert s.status == "fitted" and set(report["regression"]) == {"MS", "RGB"}

    def test_test_runs_must_be_new(self, fitted, data):
        (v, Y, lab, ids), (vv, Yv, labv, idsv), _ = data
        with pytest.raises(ValueError, match="training runs"):
            fitted.test(v, Y, lab, ids)
        with pytest.raises(ValueError, match="validation runs"):
            fitted.test_classifier(vv, labv, idsv)

    def test_regressors_cannot_use_test_runs(self, data):
        (v, Y, lab, ids), (vv, Yv, labv, idsv), (vt, Yt, labt, idst) = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, random_state=0)
        s.fit_classifier(v, ids, lab, vv, labv, idsv)
        s.test_classifier(vt, labt, idst)
        with pytest.raises(ValueError, match="test the classifier"):
            s.fit_regressors(vt, Yt, idst, labt)


# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------

class TestPredict:
    def test_shapes_and_routing(self, fitted, data):
        *_, (vt, Yt, labt, _) = data
        p = fitted.predict(vt)
        n = len(vt)
        assert isinstance(p, ComponentPrediction)
        assert p.mean.shape == p.std.shape == p.outputs_within_limits.shape == (n, 2)
        assert p.probabilities.shape == (n, 3) and p.inputs_in_bounds.all()
        assert p.classifier_agrees is None
        np.testing.assert_allclose(p.probabilities.sum(1), 1)
        assert np.mean(p.class_label == labt) > 0.9
        # the class without outputs gets NaN; the others get numbers
        post = p.class_label == "post"
        assert np.isnan(p.mean[post]).all() and not p.has_regressor[post].any()
        assert np.isfinite(p.mean[~post]).all() and np.all(p.std[~post] > 0)

    def test_accuracy(self, fitted, data):
        *_, (vt, Yt, labt, _) = data
        p = fitted.predict(vt)
        ok = p.has_regressor & (p.class_label == labt)
        assert np.median(np.abs(p.mean[ok, 0] - Yt[ok, 0])) < 0.2
        assert np.median(np.abs(np.log10(p.mean[ok, 1] / Yt[ok, 1]))) < 0.1  # dex

    def test_single_point(self, fitted):
        p = fitted.predict(np.array([1.0, 0.2]))
        assert p.mean.shape == (1, 2) and p.class_label[0] == "MS"

    def test_uses_one_class_per_point(self, fitted, data):
        *_, (vt, *_rest) = data
        p = fitted.predict(vt)
        for k, rset in fitted.regressor_sets.items():
            rows = p.class_index == k
            z_mean, _ = rset.regressor.predict_moments(fitted.inputs.encode(vt[rows]))
            np.testing.assert_allclose(p.mean[rows], fitted.outputs.denormalize(z_mean, rset.scalings))

    def test_calibration_applied(self, fitted, data):
        *_, (vt, *_rest) = data
        raw = fitted.predict(vt, calibrated=False)
        cal = fitted.predict(vt)
        rows = cal.class_index == 0
        np.testing.assert_allclose(cal.std[rows], raw.std[rows] * fitted.regressor_sets[0].calibration.factors)

    def test_no_std(self, fitted, data):
        *_, (vt, *_rest) = data
        assert fitted.predict(vt, return_std=False).std is None

    def test_class_uncertainty(self, fitted, data):
        *_, (vt, *_rest) = data
        p = fitted.predict(vt, class_uncertainty=True)
        assert p.entropy.shape == (len(vt),) and np.all(p.entropy >= 0)
        assert p.mutual_information.shape == (len(vt),) and np.all(p.mutual_information >= 0)  # tree samples

    def test_samples(self, fitted, data):
        *_, (vt, *_rest) = data
        p = fitted.predict(vt[:30])
        s = fitted.predict_samples(vt[:30], n_samples=40, rng=0)
        assert s.shape[1:] == (30, 2)
        ok = p.has_regressor
        assert np.isnan(s[:, ~ok]).all() and np.isfinite(s[:, ok]).all()


# ----------------------------------------------------------------------
# Out-of-range flags and choosing the class
# ----------------------------------------------------------------------

class TestFlags:
    def test_inputs_out_of_bounds(self, fitted):
        points = np.array([[1.0, 0.2], [10.0, 0.2], [1.0, 1.5]])
        with pytest.warns(EmulatorWarning, match="2 of 3 point"):
            p = fitted.predict(points)
        np.testing.assert_array_equal(p.inputs_in_bounds, [True, False, False])
        np.testing.assert_array_equal(fitted.inputs_in_bounds(points), [True, False, False])

    def test_no_warning_when_off(self, fitted):
        with warnings.catch_warnings():
            warnings.simplefilter("error", EmulatorWarning)
            p = fitted.predict(np.array([[10.0, 0.2]]), warn=False)
        assert not p.inputs_in_bounds[0]

    def test_output_limits(self, data):
        s = fit_all(EmulatorComponent(INPUTS, make_outputs(R_upper=5.0), regressor=RF, classifier=RF, random_state=0),
                    data, test=False)
        *_, (vt, *_rest) = data
        p = s.predict(vt)
        ok = p.has_regressor
        np.testing.assert_array_equal(p.outputs_within_limits[ok, 1], p.mean[ok, 1] <= 5.0)
        assert p.outputs_within_limits[ok, 0].all()        # logL has no limits
        assert not p.outputs_within_limits[~ok].any()      # no prediction, not within limits
        assert not p.outputs_within_limits[ok, 1].all()    # some radii exceed 5

    def test_given_class(self, fitted, data):
        *_, (vt, *_rest) = data
        p = fitted.predict(vt, classes="RGB")
        assert p.has_regressor.all() and set(p.class_label) == {"RGB"}
        np.testing.assert_array_equal(p.classifier_agrees, fitted.predict(vt).class_label == "RGB")
        rset = fitted.regressor_sets[1]
        z, _ = rset.regressor.predict_moments(fitted.inputs.encode(vt))
        np.testing.assert_allclose(p.mean, fitted.outputs.denormalize(z, rset.scalings))

    def test_given_class_per_point(self, fitted):
        points = np.array([[1.0, 0.2], [1.0, 0.6]])
        p = fitted.predict(points, classes=["RGB", "MS"])
        assert list(p.class_label) == ["RGB", "MS"] and p.classifier_agrees.tolist() == [False, False]

    def test_given_class_needs_regressor(self, fitted):
        with pytest.raises(ValueError, match="no regressor"):
            fitted.predict(np.array([[1.0, 0.9]]), classes="post")
        with pytest.raises(ValueError):
            fitted.predict(np.array([[1.0, 0.9]]), classes="WD")
        with pytest.raises(ValueError, match="one class per point"):
            fitted.predict(np.array([[1.0, 0.9]]), classes=["MS", "RGB"])

    def test_given_class_out_of_bounds_warns(self, fitted):
        with pytest.warns(EmulatorWarning, match="outside the input bounds"):
            p = fitted.predict(np.array([[10.0, 0.2]]), classes="MS")
        assert not p.inputs_in_bounds[0]
        with pytest.warns(EmulatorWarning, match="outside the input bounds"):
            fitted.predict_samples(np.array([[10.0, 0.2]]), classes="MS")


# ----------------------------------------------------------------------
# No classifier (a single emulator, no mixture of experts)
# ----------------------------------------------------------------------

class TestNoClassifier:
    def test_classifier_none_with_class_output(self, data, tmp_path):
        (v, Y, lab, ids), (vv, Yv, labv, idsv), (vt, Yt, labt, idst) = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=None, random_state=0)
        assert not s.has_classifier and s.classifier_spec is None
        s.fit(v, Y, ids, lab, vv, Yv, labv, idsv, vt, Yt, labt, idst)
        assert s.classifier is None and set(s.regressor_sets) == {None}
        # rows without output values (the "post" rows) are dropped
        assert s.regressor_sets[None].n_rows == np.sum(lab != "post")
        p = s.predict(vt)
        assert p.has_regressor.all() and p.class_label is None and p.probabilities is None
        assert set(s.test_report["regression"]) == {"all"} and "accuracy" not in s.test_report
        with pytest.raises(TypeError, match="no classifier"):
            s.predict(vt, classes="MS")
        with pytest.raises(TypeError, match="no classifier"):
            s.fit_classifier(v, ids, lab)
        loaded = EmulatorComponent.load(s.save(tmp_path / "single"))
        assert not loaded.has_classifier and loaded.status == "fitted"
        np.testing.assert_allclose(loaded.predict(vt).mean, p.mean)

    def test_no_classifier_still_checks_runs(self, data):
        (v, Y, lab, ids), (vv, Yv, labv, idsv), _ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=None)
        with pytest.raises(ValueError, match="both the training and validation"):
            s.fit(v, Y, ids, lab, vv, Yv, labv, ids[: len(idsv)])

    def test_gate_ignored_without_classifier(self, data):
        (v, Y, lab, ids), *_ = data
        keep = lab != "post"
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=None, min_class_accuracy=0.9)
        s.fit(v[keep], Y[keep], ids[keep])  # no labels, no test runs: fine without a classifier
        assert s.status == "fitted"


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------

class TestEvaluate:
    def test_metrics(self, fitted, data):
        *_, (vt, Yt, labt, _) = data
        result = fitted.evaluate(vt, Yt, labt)
        assert result["accuracy"] > 0.9
        assert result["confusion"].shape == (3, 3) and result["confusion"].sum() == len(vt)
        assert set(result["regression"]) == {"MS", "RGB"}
        m = result["regression"]["RGB"]["R"]
        assert m["n"] == np.sum(labt == "RGB")
        assert 0 < m["rmse"] < 0.1 and 0 < m["coverage_1sigma"] <= 1 and m["z_rms"] > 0


# ----------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------

class TestSave:
    def test_round_trip(self, fitted, data, tmp_path):
        *_, (vt, *_rest) = data
        loaded = EmulatorComponent.load(fitted.save(tmp_path / "s"))
        assert loaded.inputs == fitted.inputs and loaded.outputs == fitted.outputs
        assert loaded.status == "fitted" and loaded.fitted_classes == fitted.fitted_classes
        assert loaded.class_calibration is None and loaded.probability_calibration is None
        np.testing.assert_array_equal(loaded.test_report["confusion"], fitted.test_report["confusion"])
        assert loaded.test_report["regression"] == fitted.test_report["regression"]
        assert loaded.classifier_test["recall"] == fitted.classifier_test["recall"]
        assert all(loaded.regressor_sets[k].calibration.method == "quantile" for k in loaded.regressor_sets)
        a, b = fitted.predict(vt), loaded.predict(vt)
        np.testing.assert_allclose(a.mean, b.mean)
        np.testing.assert_allclose(a.std, b.std)
        np.testing.assert_allclose(a.probabilities, b.probabilities)
        assert list(a.class_label) == list(b.class_label)

    def test_run_roles_survive(self, fitted, data, tmp_path):
        (v, Y, lab, ids), *_ = data
        loaded = EmulatorComponent.load(fitted.save(tmp_path / "s"))
        with pytest.raises(ValueError, match="training runs"):
            loaded.test(v, Y, lab, ids)

    def test_skipped_round_trip(self, data, tmp_path):
        (v, Y, lab, ids), *_ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_runs=200).fit(v, Y, ids, lab)
        loaded = EmulatorComponent.load(s.save(tmp_path / "s"))
        assert loaded.skipped_classes == {"MS": 150, "RGB": 150}
        assert loaded.summary() == s.summary()

    def test_below_threshold_round_trip(self, data, tmp_path):
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_class_accuracy=0.9, random_state=0)
        fit_all(s, shuffled_test_labels(data))
        loaded = EmulatorComponent.load(s.save(tmp_path / "gate"))
        assert loaded.status == "classifier below threshold" and loaded.classifier_passed is False

    def test_bad_version(self, fitted, tmp_path):
        path = fitted.save(tmp_path / "s")
        with open(f"{path}/component.json") as f:
            info = json.load(f)
        info["format_version"] = 99
        with open(f"{path}/component.json", "w") as f:
            json.dump(info, f)
        with pytest.raises(ValueError, match="format_version"):
            EmulatorComponent.load(path)


# ----------------------------------------------------------------------
# Neural networks end to end (small and short)
# ----------------------------------------------------------------------

def test_neural_network_component(data, tmp_path):
    nn = ModelSpec("neural_network", n_members=2,
                   options={"hidden": [32, 32], "max_epochs": 150, "patience": 30, "device": "cpu"})
    s = fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=nn, classifier=nn, min_class_accuracy=0.8,
                                  probability_calibration="temperature", random_state=0), data)
    *_, (vt, Yt, labt, _) = data
    assert s.status == "fitted" and s.class_calibration is not None
    cal, raw = s.predict(vt), s.predict(vt, calibrated=False)
    np.testing.assert_allclose(cal.probabilities.sum(1), 1, rtol=1e-6)
    np.testing.assert_array_equal(cal.class_index, raw.class_index)  # the most probable class never changes
    p = s.predict(vt, class_uncertainty=True)
    assert np.mean(p.class_label == labt) > 0.8
    assert p.mutual_information is not None
    assert s.predict_samples(vt[:10]).shape == (100, 10, 2)  # 2 members x 50 dropout passes (default MC dropout)
    loaded = EmulatorComponent.load(s.save(tmp_path / "nn"))
    np.testing.assert_allclose(loaded.predict(vt).mean, p.mean, rtol=1e-5, equal_nan=True)
    assert loaded.class_calibration.temperature == s.class_calibration.temperature



# ----------------------------------------------------------------------
# Optional run IDs (one row per run)
# ----------------------------------------------------------------------

def make_single_rows(n, seed):
    """Independent single-row 'runs', e.g. one tip-of-the-RGB model each: (values, Y, labels)."""
    rng = np.random.default_rng(seed)
    values = np.column_stack([np.exp(rng.uniform(np.log(0.5), np.log(5.0), n)), rng.uniform(0.02, 0.98, n)])
    labels = _class_of(values[:, 1])
    Y = _truth(values, labels)
    Y[labels == "post"] = np.nan
    return values, Y, labels


@pytest.fixture(scope="module")
def rows():
    """(training, validation, test) single-row runs without run IDs."""
    return make_single_rows(1500, 1), make_single_rows(400, 2), make_single_rows(400, 3)


class TestOptionalRunIds:

    def test_rows_are_runs(self, rows):
        (v, Y, lab), (vv, Yv, labv), (vt, Yt, labt) = rows
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, random_state=0)
        s.fit(v, Y, None, lab, vv, Yv, labv, None, vt, Yt, labt, None)
        assert s.class_runs == {c: int(np.sum(lab == c)) for c in CLASSES}  # min_runs counted rows
        assert s.regressor_sets[0].n_runs == s.regressor_sets[0].n_rows == np.sum(lab == "MS")
        assert s.classifier_split_validation  # 400 validation rows, split by row
        assert s.test_report["n_runs"] == len(vt) and "boundaries" not in s.test_report
        assert np.mean(s.predict(vt).class_label == labt) > 0.9

    def test_min_runs_counts_rows(self, rows):
        (v, Y, lab), *_ = rows
        n_ms = int(np.sum(lab == "MS"))
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_runs=n_ms + 1)
        s.fit(v, Y, None, lab)
        assert "MS" in s.skipped_classes and s.skipped_classes["MS"] == n_ms

    def test_nothing_recorded_and_save(self, rows, tmp_path):
        (v, Y, lab), (vv, Yv, labv), (vt, Yt, labt) = rows
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, random_state=0)
        s.fit(v, Y, None, lab, vv, Yv, labv, None, vt, Yt, labt, None)
        assert s._used_runs == {"training": set(), "validation": set()} and s._test_runs == set()
        loaded = EmulatorComponent.load(s.save(tmp_path / "rows"))
        np.testing.assert_allclose(loaded.predict(vt).mean, s.predict(vt).mean, equal_nan=True)

    def test_mixed_roles(self, data, rows):
        # run IDs for training, none for validation: still works
        (v, Y, lab, ids), *_ = data
        _, (vv, Yv, labv), _ = rows
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, random_state=0)
        s.fit(v, Y, ids, lab, vv, Yv, labv, None)
        assert s.status == "fitted"

    def test_without_classifier(self, rows):
        (v, Y, lab), *_ = rows
        keep = lab == "MS"
        s = EmulatorComponent(INPUTS, make_outputs().without("phase"), regressor=RF)
        s.fit(v[keep], Y[keep])
        assert s.regressor_sets[None].n_runs == keep.sum()


# ----------------------------------------------------------------------
# Two calibrations: 68.3% and 95%
# ----------------------------------------------------------------------

class TestDualCalibration:
    def test_both_fitted(self, fitted):
        for rset in fitted.regressor_sets.values():
            assert list(rset.calibrations) == [pytest.approx(0.6827, abs=1e-3), 0.95]
            assert rset.calibration is rset.calibrations[next(iter(rset.calibrations))]

    def test_95_on_calibration_half(self, fitted, data):
        # by construction 95% of calibration-half errors lie within 1.96 calibrated std
        _, (vv, Yv, labv, idsv), _ = data
        half = fitted._calibration_half(idsv)
        cal = fitted.evaluate(vv[half], Yv[half], labv[half], coverage=0.95)["regression"]
        for cls in ("MS", "RGB"):
            for out in ("logL", "R"):
                assert cal[cls][out]["coverage_95"] == pytest.approx(0.95, abs=0.03)

    def test_95_is_wider(self, fitted, data):
        *_, (vt, *_rest) = data
        typical, tail = fitted.predict(vt), fitted.predict(vt, coverage=0.95)
        assert typical.coverage == pytest.approx(0.6827, abs=1e-3) and tail.coverage == 0.95
        ok = typical.has_regressor
        np.testing.assert_allclose(typical.mean[ok], tail.mean[ok])
        # heavier-than-Gaussian tails: the 95% calibration widens the std
        assert np.median(tail.std[ok] / typical.std[ok]) > 1.0

    def test_unknown_coverage(self, fitted):
        with pytest.raises(ValueError, match="no calibration for coverage"):
            fitted.predict(np.array([[1.0, 0.2]]), coverage=0.9)
        with pytest.raises(ValueError, match="no calibration for coverage"):
            fitted.predict_samples(np.array([[1.0, 0.2]]), coverage=0.9)

    def test_samples_use_chosen_calibration(self, fitted, data):
        *_, (vt, *_rest) = data
        a = fitted.predict_samples(vt[:20], rng=0)
        b = fitted.predict_samples(vt[:20], coverage=0.95, rng=0)
        ok = np.isfinite(a[0, :, 0])
        spread_a = np.std(np.log10(a[:, ok, 1]), axis=0)
        spread_b = np.std(np.log10(b[:, ok, 1]), axis=0)
        assert np.median(spread_b / spread_a) > 1.0

    def test_report_by_coverage(self, fitted):
        by = dict((round(c, 3), r) for c, r in fitted.test_report["regression_by_coverage"])
        assert set(by) == {0.683, 0.95}
        assert by[0.683] == fitted.test_report["regression"]

    def test_single_coverage(self, data):
        s = fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, coverages=0.9,
                                      random_state=0), data, test=False)
        assert all(list(r.calibrations) == [0.9] for r in s.regressor_sets.values())
        assert s.predict(data[2][0]).coverage == 0.9

    def test_rms_has_one(self, data):
        s = fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, calibration="rms",
                                      random_state=0), data, test=False)
        assert all(list(r.calibrations) == [None] for r in s.regressor_sets.values())
        assert s.predict(data[2][0]).coverage is None
        with pytest.raises(ValueError, match="rms"):
            s.predict(data[2][0], coverage=0.95)

    def test_bad_coverages(self):
        with pytest.raises(ValueError, match="repeat"):
            EmulatorComponent(INPUTS, make_outputs(), coverages=(0.9, 0.9))
        with pytest.raises(ValueError, match="coverages"):
            EmulatorComponent(INPUTS, make_outputs(), coverages=())

    def test_round_trip(self, fitted, data, tmp_path):
        *_, (vt, *_rest) = data
        loaded = EmulatorComponent.load(fitted.save(tmp_path / "dual"))
        np.testing.assert_allclose(loaded.predict(vt, coverage=0.95).std, fitted.predict(vt, coverage=0.95).std)
        assert loaded.coverages == fitted.coverages


# ----------------------------------------------------------------------
# Boundary diagnostics
# ----------------------------------------------------------------------

class TestBoundaries:
    def test_crossings_found(self, fitted, data):
        *_, (vt, Yt, labt, idst) = data
        report = fitted.boundary_crossings(vt, labt, idst, Yt)
        # each of the 40 test tracks crosses MS->RGB once and RGB->post once
        assert report["n_crossings"] == 80 and report["without_regressor"] == 40
        (pair,) = report["pairs"]
        assert pair["classes"] == ["MS", "RGB"] and pair["n_crossings"] == 40
        rows = pair["crossings"]["rows"]
        assert np.all(labt[rows[:, 0]] == "MS") and np.all(labt[rows[:, 1]] == "RGB")
        assert np.all(idst[rows[:, 0]] == idst[rows[:, 1]])

    def test_jump_matches_experts(self, fitted, data):
        *_, (vt, Yt, labt, idst) = data
        pair = fitted.boundary_crossings(vt, labt, idst)["pairs"][0]
        rows = pair["crossings"]["rows"]
        mid = 0.5 * (fitted.inputs.encode(vt[rows[:, 0]]) + fitted.inputs.encode(vt[rows[:, 1]]))
        m0, s0 = fitted._transformed(0, mid)
        m1, s1 = fitted._transformed(1, mid)
        np.testing.assert_allclose(pair["crossings"]["jump"], m0 - m1)
        np.testing.assert_allclose(pair["crossings"]["jump_z"], np.abs(m0 - m1) / np.sqrt(s0 ** 2 + s1 ** 2))

    def test_discontinuous_truth_gives_large_jump(self, fitted, data):
        # in the synthetic data logL jumps by 1 dex and R by a factor ~3 at MS->RGB: the experts must disagree
        *_, (vt, Yt, labt, idst) = data
        out = fitted.boundary_crossings(vt, labt, idst, Yt)["pairs"][0]["outputs"]
        assert out["logL"]["abs_jump"]["median"] > 0.5 and out["logL"]["jump_z"]["median"] > 2
        # each expert is accurate on its own side and wrong on the other side
        assert out["logL"]["own_abs_z"]["median"] < out["logL"]["cross_abs_z"]["median"]

    def test_respects_row_order_within_runs(self, fitted, data):
        *_, (vt, Yt, labt, idst) = data
        shuffle = np.random.default_rng(0).permutation(len(vt))
        # shuffling whole rows breaks track order, so the crossings change ...
        mixed = fitted.boundary_crossings(vt[shuffle], labt[shuffle], idst[shuffle], details=False)
        assert mixed["n_crossings"] != 80
        # ... but shuffling the runs while keeping each run's rows in order does not
        runs = np.unique(idst)
        order = np.concatenate([np.flatnonzero(idst == r) for r in np.random.default_rng(1).permutation(runs)])
        kept = fitted.boundary_crossings(vt[order], labt[order], idst[order], details=False)
        assert kept["n_crossings"] == 80

    def test_in_test_report_without_details(self, fitted):
        b = fitted.test_report["boundaries"]
        assert b["n_crossings"] == 80 and "crossings" not in b["pairs"][0]

    def test_needs_classifier(self, data):
        (v, Y, lab, ids), *_ = data
        keep = lab == "MS"
        s = EmulatorComponent(INPUTS, make_outputs().without("phase"), regressor=RF).fit(v[keep], Y[keep], ids[keep])
        with pytest.raises(TypeError, match="classifier"):
            s.boundary_crossings(v, lab, ids)
        with pytest.raises(TypeError, match="classifier"):
            s.error_by_confidence(v, Y, lab)

    def test_error_by_confidence(self, fitted, data):
        *_, (vt, Yt, labt, _) = data
        result = fitted.error_by_confidence(vt, Yt, labt)
        assert [b["range"] for b in result["bins"]] == [[0.0, 0.5], [0.5, 0.7], [0.7, 0.9], [0.9, 0.99],
                                                       [0.99, 1.0]]
        assert sum(b["n_rows"] for b in result["bins"]) == len(vt)
        top = result["bins"][-1]
        assert top["accuracy"] > 0.9 and set(top["outputs"]) == {"logL", "R"}
        assert fitted.test_report["by_confidence"]["bins"][-1]["n_rows"] == top["n_rows"]

    def test_error_by_confidence_bins(self, fitted, data):
        *_, (vt, Yt, labt, _) = data
        result = fitted.error_by_confidence(vt, Yt, labt, bins=(0.0, 1.0))
        assert result["bins"][0]["n_rows"] == len(vt)
        with pytest.raises(ValueError, match="increasing"):
            fitted.error_by_confidence(vt, Yt, labt, bins=(0.5, 0.2))

    def test_between_expert_variance(self, fitted, data):
        *_, (vt, *_rest) = data
        p = fitted.predict(vt, expert_disagreement=True)
        v = p.between_expert_variance
        assert v.shape == (len(vt), 2) and np.all(v[np.isfinite(v)] >= 0)
        # points where one expert is certain have no disagreement
        certain = np.max(p.probabilities[:, :2], axis=1) > 1 - 1e-9
        certain &= p.probabilities[:, 2] < 1e-6
        assert np.allclose(v[certain], 0)
        # a point given equal weight on MS and RGB: V = w(1-w)(mu_MS - mu_RGB)^2 with w = 1/2
        X = fitted.inputs.encode(vt[:1])
        probabilities = np.array([[0.5, 0.5, 0.0]])
        m0, _ = fitted._transformed(0, X, calibrated=False)
        m1, _ = fitted._transformed(1, X, calibrated=False)
        np.testing.assert_allclose(fitted._between_expert_variance(X, probabilities), 0.25 * (m0 - m1) ** 2)
        assert fitted.predict(vt).between_expert_variance is None

    def test_between_expert_variance_without_classifier(self, data):
        (v, Y, lab, ids), *_ = data
        keep = lab == "MS"
        s = EmulatorComponent(INPUTS, make_outputs().without("phase"), regressor=RF).fit(v[keep], Y[keep], ids[keep])
        assert np.all(s.predict(v[:5], expert_disagreement=True).between_expert_variance == 0)

    def test_round_trip(self, fitted, tmp_path):
        loaded = EmulatorComponent.load(fitted.save(tmp_path / "b"))
        assert loaded.test_report["boundaries"] == fitted.test_report["boundaries"] or \
            json.dumps(loaded.test_report["boundaries"], default=str) == \
            json.dumps(fitted.test_report["boundaries"], default=str)
        assert loaded.test_report["by_confidence"]["bins"][-1]["n_rows"] == \
            fitted.test_report["by_confidence"]["bins"][-1]["n_rows"]



# ----------------------------------------------------------------------
# Which classes get regressors (no 'acceptable' field)
# ----------------------------------------------------------------------

class TestClassesWithRegressors:
    def test_class_without_outputs(self, fitted):
        assert fitted.classes_without_outputs == {"post": ["logL", "R"]}
        assert fitted.skipped_classes == {} and "post" not in fitted.fitted_classes
        assert fitted.summary()["classes_without_outputs"] == {"post": ["logL", "R"]}

    def test_every_class_with_outputs_gets_a_regressor(self, data):
        # give the "post" rows outputs: all three classes are emulated, no field needed
        (v, Y, lab, ids), (vv, Yv, labv, idsv), _ = data
        def fill(values, Y, labels):
            Y = Y.copy()
            post = labels == "post"
            Y[post] = np.column_stack([3.5 * np.log10(values[post, 0]) + 3.0, 20 * values[post, 0] ** 0.8])
            return Y
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, random_state=0)
        s.fit(v, fill(v, Y, lab), ids, lab, vv, fill(vv, Yv, labv), labv, idsv)
        assert s.fitted_classes == CLASSES and s.classes_without_outputs == {}

    def test_partial_outputs_warn(self, data):
        (v, Y, lab, ids), *_ = data
        Y = Y.copy()
        Y[lab == "RGB", 1] = np.nan  # RGB rows have logL but no R
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF)
        with pytest.warns(EmulatorWarning, match="none for \\['R'\\]"):
            s.fit(v, Y, ids, lab)
        assert s.classes_without_outputs == {"RGB": ["R"], "post": ["logL", "R"]}
        assert s.fitted_classes == ("MS",)

    def test_without_outputs_is_not_skipped(self, data):
        # a class with no outputs is reported as such, not as short of runs
        (v, Y, lab, ids), *_ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, min_runs=1000)
        s.fit(v, Y, ids, lab)
        assert set(s.skipped_classes) == {"MS", "RGB"} and set(s.classes_without_outputs) == {"post"}

    def test_round_trip(self, fitted, tmp_path):
        loaded = EmulatorComponent.load(fitted.save(tmp_path / "w"))
        assert loaded.classes_without_outputs == fitted.classes_without_outputs

    def test_no_classifier_needs_no_labels(self, data):
        (v, Y, lab, ids), (vv, Yv, labv, idsv), _ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=None, random_state=0)
        s.fit(v, Y, ids, val_values=vv, val_Y=Yv, val_run_ids=idsv)  # no labels anywhere
        assert s.regressor_sets[None].n_rows == np.sum(lab != "post")


# ----------------------------------------------------------------------
# Correlation between outputs
# ----------------------------------------------------------------------

class TestOutputCorrelation:
    def test_fitted_per_class(self, fitted):
        for rset in fitted.regressor_sets.values():
            c = rset.correlation
            assert c is not None and c.matrix.shape == (2, 2)
            np.testing.assert_allclose(np.diag(c.matrix), 1)
            assert np.linalg.eigvalsh(c.matrix).min() > 0 and 0 <= c.shrinkage <= 1
            assert c.n_runs == len(set(np.flatnonzero(fitted._calibration_half(np.arange(1000, 1040)))))

    def test_fitted_on_calibration_half(self, fitted, data):
        from ale.uncertainty import OutputCorrelation
        _, (vv, Yv, labv, idsv), _ = data
        rows = fitted._calibration_half(idsv) & (labv == "RGB")
        rset = fitted.regressor_sets[1]
        X = fitted.inputs.encode(vv[rows])
        mean, var = rset.regressor.predict_moments(X)
        expected = OutputCorrelation.fit(fitted.outputs.normalize(Yv[rows], rset.scalings) - mean, np.sqrt(var),
                                         idsv[rows])
        np.testing.assert_allclose(rset.correlation.matrix, expected.matrix)

    def test_covariance_in_prediction(self, fitted, data):
        *_, (vt, *_rest) = data
        p = fitted.predict(vt, return_covariance=True)
        ok = p.has_regressor
        assert p.covariance.shape == (len(vt), 2, 2) and p.correlated[ok].all() and not p.correlated[~ok].any()
        np.testing.assert_allclose(np.diagonal(p.covariance[ok], axis1=1, axis2=2), p.std[ok] ** 2)
        for k in fitted.regressor_sets:
            rows = p.class_index == k
            R = fitted.regressor_sets[k].correlation.matrix
            np.testing.assert_allclose(p.covariance[rows, 0, 1], p.std[rows, 0] * p.std[rows, 1] * R[0, 1])
        assert np.isnan(p.covariance[~ok]).all()
        assert fitted.predict(vt).covariance is None

    def test_covariance_follows_calibration(self, fitted, data):
        *_, (vt, *_rest) = data
        a = fitted.predict(vt, return_covariance=True)
        b = fitted.predict(vt, coverage=0.95, return_covariance=True)
        ok = a.has_regressor
        # same R, wider stds: the correlation implied by the covariance is unchanged
        corr = lambda c: c[:, 0, 1] / np.sqrt(c[:, 0, 0] * c[:, 1, 1])  # noqa: E731
        np.testing.assert_allclose(corr(a.covariance[ok]), corr(b.covariance[ok]))

    def test_covariance_needs_std(self, fitted):
        with pytest.raises(ValueError, match="return_std"):
            fitted.predict(np.array([[1.0, 0.2]]), return_std=False, return_covariance=True)

    def test_no_calibration_means_identity(self, data):
        (v, Y, lab, ids), *_ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF).fit(v, Y, ids, lab)
        p = s.predict(v[:20], return_covariance=True)
        ok = p.has_regressor
        assert not p.correlated.any() and np.all(p.covariance[ok, 0, 1] == 0)

    def test_check_in_test_report(self, fitted):
        checks = {c["class"]: c for c in fitted.test_report["correlation_check"]}
        assert set(checks) == {"MS", "RGB"}
        check = checks["RGB"]
        assert check["n_runs"] == 40 and len(check["pairs"]) == 1
        assert check["pairs"][0]["outputs"] == ["logL", "R"] and np.isfinite(check["pairs"][0]["z"])

    def test_round_trip(self, fitted, data, tmp_path):
        *_, (vt, *_rest) = data
        loaded = EmulatorComponent.load(fitted.save(tmp_path / "corr"))
        np.testing.assert_allclose(loaded.predict(vt, return_covariance=True).covariance,
                                   fitted.predict(vt, return_covariance=True).covariance, equal_nan=True)
        assert loaded.test_report["correlation_check"] == fitted.test_report["correlation_check"]


# ----------------------------------------------------------------------
# Distance to the training data
# ----------------------------------------------------------------------

class TestDistance:
    def test_training_rows_are_near(self, fitted, data):
        (v, Y, lab, ids), *_ = data
        p = fitted.predict(v)
        ok = p.has_regressor & (p.class_label == lab)
        np.testing.assert_allclose(p.distance_to_training[ok], 0, atol=1e-12)
        assert p.near_training[ok].all()

    def test_matches_unit_box_euclidean(self, fitted, data):
        (v, Y, lab, ids), *_ = data
        point = np.array([[1.3, 0.3]])
        p = fitted.predict(point)
        X_train = fitted.inputs.encode(v[lab == p.class_label[0]])
        expected = np.min(np.linalg.norm(X_train - fitted.inputs.encode(point), axis=1))
        assert p.distance_to_training[0] == pytest.approx(expected)
        # log-space mass: the unit box is log10(mass) rescaled to [0, 1] over [0.5, 5]
        np.testing.assert_allclose(fitted.inputs.encode(np.array([[np.sqrt(0.5 * 5), 0.5]]))[0], [0.5, 0.5])

    def test_far_point(self, fitted):
        p = fitted.predict(np.array([[40.0, 0.2]]), warn=False)  # far outside the mass range
        assert not p.near_training[0] and p.distance_ratio[0] > 10

    def test_reference_from_calibration_runs(self, fitted, data):
        _, (vv, Yv, labv, idsv), _ = data
        rows = fitted._calibration_half(idsv) & (labv == "MS")
        rset = fitted.regressor_sets[0]
        d = rset.distance.distance(fitted.inputs.encode(vv[rows]))
        assert rset.distance.threshold == pytest.approx(np.quantile(d, 0.95))
        assert rset.distance.median == pytest.approx(np.median(d))

    def test_off_and_no_regressor(self, fitted, data):
        *_, (vt, *_rest) = data
        assert fitted.predict(vt, distance=False).distance_to_training is None
        p = fitted.predict(vt)
        assert np.isnan(p.distance_to_training[~p.has_regressor]).all()

    def test_quantile_setting(self, data):
        s = fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, distance_quantile=0.5,
                                      random_state=0), data, test=False)
        assert s.regressor_sets[0].distance.threshold == pytest.approx(s.regressor_sets[0].distance.median)
        with pytest.raises(ValueError, match="distance_quantile"):
            EmulatorComponent(INPUTS, make_outputs(), distance_quantile=1.0)

    def test_check_in_test_report(self, fitted):
        checks = {c["class"]: c for c in fitted.test_report["distance_check"]}
        assert set(checks) == {"MS", "RGB"}
        assert 0 <= checks["MS"]["far_fraction"] <= 0.3 and checks["MS"]["median_ratio"] > 0

    def test_round_trip(self, fitted, data, tmp_path):
        *_, (vt, *_rest) = data
        loaded = EmulatorComponent.load(fitted.save(tmp_path / "dist"))
        a, b = fitted.predict(vt), loaded.predict(vt)
        np.testing.assert_allclose(a.distance_to_training, b.distance_to_training, equal_nan=True)
        np.testing.assert_array_equal(a.near_training, b.near_training)


# ----------------------------------------------------------------------
# Limiting which classes get regressors
# ----------------------------------------------------------------------

class TestRegressClasses:
    def test_only_listed_classes(self, data, tmp_path):
        s = fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, regress_classes=["RGB"],
                                      random_state=0), data)
        assert s.fitted_classes == ("RGB",) and s.excluded_classes == ("MS", "post")
        assert s.summary()["excluded_classes"] == ["MS", "post"] and s.classes_without_outputs == {}
        *_, (vt, *_rest) = data
        p = s.predict(vt)
        assert np.all(p.has_regressor == (p.class_label == "RGB"))  # the classifier still covers every class
        with pytest.raises(ValueError, match="no regressor"):
            s.predict(vt, classes="MS")
        loaded = EmulatorComponent.load(s.save(tmp_path / "rgb"))
        assert loaded.regress_classes == ("RGB",) and loaded.excluded_classes == ("MS", "post")

    def test_order_and_duplicates(self):
        s = EmulatorComponent(INPUTS, make_outputs(), regress_classes=["RGB", "MS", "RGB"])
        assert s.regress_classes == ("MS", "RGB")

    def test_bad(self):
        with pytest.raises(ValueError):
            EmulatorComponent(INPUTS, make_outputs(), regress_classes=["WD"])
        with pytest.raises(ValueError, match="at least one"):
            EmulatorComponent(INPUTS, make_outputs(), regress_classes=[])
        with pytest.raises(ValueError, match="needs a classifier"):
            EmulatorComponent(INPUTS, make_outputs(), classifier=None, regress_classes=["MS"])

    def test_listed_class_still_needs_outputs_and_runs(self, data):
        (v, Y, lab, ids), *_ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, regress_classes=["MS", "post"])
        s.fit(v, Y, ids, lab)
        assert s.fitted_classes == ("MS",) and s.classes_without_outputs == {"post": ["logL", "R"]}


# ----------------------------------------------------------------------
# Consistency of the outputs across declared class boundaries
# ----------------------------------------------------------------------

def continuous_runs(n_runs, start=0, seed=0, points=40):
    """Tracks whose outputs are continuous through the MS -> RGB boundary (a = 0.45)."""
    rng = np.random.default_rng(seed)
    mass = np.exp(rng.uniform(np.log(0.5), np.log(5.0), n_runs))
    age = np.tile(np.linspace(0.02, 0.98, points), n_runs)
    values = np.column_stack([np.repeat(mass, points), age])
    labels = _class_of(age)
    Y = np.column_stack([3.5 * np.log10(values[:, 0]) + 2 * values[:, 1],
                         values[:, 0] ** 0.8 * np.exp(1.5 * values[:, 1])])
    Y[labels == "post"] = np.nan
    return values, Y, labels, np.repeat(np.arange(start, start + n_runs), points)


@pytest.fixture(scope="module")
def continuous():
    data = (continuous_runs(150, 0, 1), continuous_runs(40, 1000, 2), continuous_runs(40, 2000, 3))
    # a plain ensemble (no dropout): this tests the diagnostic on experts that do meet cleanly
    nn = ModelSpec("neural_network", n_members=3,
                   options={"hidden": [64, 64], "max_epochs": 300, "patience": 40, "device": "cpu", "dropout": 0.0})
    component = fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=nn, classifier=RF, random_state=0,
                                          boundary_groups=[["MS", "RGB"]]), data)
    return data, component


class TestBoundaryConsistency:
    def test_continuous_outputs_are_consistent(self, continuous):
        data, s = continuous
        vt, Yt, labt, idst = data[2]
        r = s.boundary_consistency(vt, labt, idst, [["MS", "RGB"]], Yt)
        (pair,) = r["checked"]
        assert r["consistent"] is True and pair["consistent"] is True and pair["n_crossings"] == 40
        for name in ("logL", "R"):
            assert pair["outputs"][name]["fraction_above"] <= 0.10
            assert pair["outputs"][name]["jump_z"]["median"] < 1

    def test_discontinuous_outputs_are_not(self, fitted, data):
        # the default toy tracks jump at MS -> RGB by construction
        *_, (vt, Yt, labt, idst) = data
        r = fitted.boundary_consistency(vt, labt, idst, [["MS", "RGB"]], Yt)
        assert r["consistent"] is False
        assert all(o["consistent"] is False for o in r["checked"][0]["outputs"].values())

    def test_only_declared_pairs_are_checked(self, fitted, data):
        *_, (vt, Yt, labt, idst) = data
        r = fitted.boundary_consistency(vt, labt, idst, [["MS", "RGB"]])
        assert [c["classes"] for c in r["checked"]] == [["MS", "RGB"]]
        assert r["not_checked"] == [{"classes": ["RGB", "post"], "n_crossings": 40}]

    def test_declared_pair_without_regressor(self, fitted, data):
        *_, (vt, Yt, labt, idst) = data
        r = fitted.boundary_consistency(vt, labt, idst, [["RGB", "post"]])
        assert r["checked"] == [] and r["consistent"] is None
        assert r["without_regressor"] == [{"classes": ["RGB", "post"], "n_crossings": 40, "missing": ["post"]}]
        assert r["not_checked"] == [{"classes": ["MS", "RGB"], "n_crossings": 40}]

    def test_groups_expand_to_pairs(self, fitted, data):
        *_, (vt, Yt, labt, idst) = data
        r = fitted.boundary_consistency(vt, labt, idst, [["MS", "RGB", "post"]])
        # MS|post is declared but no track goes straight from MS to post
        assert r["no_crossings"] == [{"classes": ["MS", "post"]}]
        assert [c["classes"] for c in r["checked"]] == [["MS", "RGB"]]
        assert r["groups"] == [["MS", "RGB", "post"]] and r["not_checked"] == []

    def test_threshold_settings(self, continuous):
        data, s = continuous
        vt, Yt, labt, idst = data[2]
        strict = s.boundary_consistency(vt, labt, idst, [["MS", "RGB"]], z_threshold=1e-6, max_fraction=0.0)
        assert strict["consistent"] is False  # every jump exceeds a tiny threshold
        with pytest.raises(ValueError, match="z_threshold"):
            s.boundary_consistency(vt, labt, idst, [["MS", "RGB"]], z_threshold=0)
        with pytest.raises(ValueError, match="max_fraction"):
            s.boundary_consistency(vt, labt, idst, [["MS", "RGB"]], max_fraction=2)

    def test_details(self, fitted, data):
        *_, (vt, Yt, labt, idst) = data
        r = fitted.boundary_consistency(vt, labt, idst, [["MS", "RGB"]], details=True)
        assert r["checked"][0]["crossings"]["jump_z"].shape == (40, 2)
        assert "crossings" not in fitted.boundary_consistency(vt, labt, idst, [["MS", "RGB"]])["checked"][0]

    def test_bad_groups(self, fitted, data):
        *_, (vt, Yt, labt, idst) = data
        for groups, error in (([["MS"]], ValueError), ([], ValueError), (["MS"], TypeError),
                              ([["MS", "WD"]], ValueError)):
            with pytest.raises(error):
                fitted.boundary_consistency(vt, labt, idst, groups)

    def test_in_test_report(self, continuous, fitted):
        data, s = continuous
        assert s.boundary_groups == (("MS", "RGB"),)
        report = s.test_report["boundary_consistency"]
        assert report["consistent"] is True and "boundaries" not in s.test_report
        # without boundary_groups the report keeps the all-pairs summary, with no verdict
        assert "boundaries" in fitted.test_report and "boundary_consistency" not in fitted.test_report

    def test_setting_validated_and_saved(self, continuous, tmp_path):
        with pytest.raises(ValueError):
            EmulatorComponent(INPUTS, make_outputs(), boundary_groups=[["MS", "WD"]])
        with pytest.raises(ValueError, match="needs a classifier"):
            EmulatorComponent(INPUTS, make_outputs(), classifier=None, boundary_groups=[["MS", "RGB"]])
        _, s = continuous
        loaded = EmulatorComponent.load(s.save(tmp_path / "groups"))
        assert loaded.boundary_groups == (("MS", "RGB"),)
        assert loaded.test_report["boundary_consistency"]["consistent"] is True

    def test_boundary_crossings_pair_filter(self, fitted, data):
        *_, (vt, Yt, labt, idst) = data
        r = fitted.boundary_crossings(vt, labt, idst, pairs=[("RGB", "MS")])
        assert [p["classes"] for p in r["pairs"]] == [["MS", "RGB"]]
        assert {tuple(c["classes"]): c["both_have_regressors"] for c in r["crossing_counts"]} == \
            {("MS", "RGB"): True, ("RGB", "post"): False}
        with pytest.raises(ValueError, match="two different"):
            fitted.boundary_crossings(vt, labt, idst, pairs=[("MS", "MS")])


# ----------------------------------------------------------------------
# Class-probability calibration: the check, and Platt / isotonic / rows
# ----------------------------------------------------------------------

class TestNearBoundaryRows:
    def test_window(self, fitted):
        # one track of 10 rows: MS x5, RGB x3, post x2 -> class changes after rows 4 and 7
        labels = np.array([0] * 5 + [1] * 3 + [2] * 2)
        ids = np.zeros(10)
        np.testing.assert_array_equal(np.flatnonzero(fitted._near_boundary_rows(labels, ids, 1)), [4, 5, 7, 8])
        np.testing.assert_array_equal(np.flatnonzero(fitted._near_boundary_rows(labels, ids, 2)),
                                      [3, 4, 5, 6, 7, 8, 9])

    def test_runs_kept_apart_and_order(self, fitted):
        labels = np.array([0, 0, 1, 1, 0, 0, 0, 1])
        ids = np.array([1, 1, 1, 1, 2, 2, 2, 2])
        # run 1 changes after its row 1; run 2 after its row 6; no change between rows 3 and 4 (different runs)
        np.testing.assert_array_equal(np.flatnonzero(fitted._near_boundary_rows(labels, ids, 1)), [1, 2, 6, 7])

    def test_without_run_ids(self, fitted):
        labels = np.array([0, 1, 0, 1])
        assert not fitted._near_boundary_rows(labels, fitted._run_ids(None, 4, "x"), 2).any()


class TestCalibrationCheck:
    def test_in_reports(self, fitted):
        check = fitted.test_report["calibration_check"]
        assert check == fitted.classifier_test["calibration_check"]
        assert 0 <= check["overall"]["ece"] <= 1 and check["overall"]["n_rows"] == 400
        near = check["near_boundary"]
        assert near is not None and near["n_rows"] == 40 * 7  # window 2 around both class changes of each track
        assert len(check["overall"]["bins"]) == 10

    def test_ece_formula(self, fitted, data):
        *_, (vt, Yt, labt, idst) = data
        check = fitted.classifier_calibration(vt, labt, idst, n_bins=5)
        p = fitted._probabilities(fitted.inputs.encode(vt))
        conf, correct = p.max(1), p.argmax(1) == fitted.class_output.to_index(labt)
        expected = 0.0
        for lo, hi in zip(np.linspace(0, 1, 6)[:-1], np.linspace(0, 1, 6)[1:]):
            inside = (conf > lo) & (conf <= hi) | ((conf == 0) & (lo == 0))
            if inside.any():
                expected += inside.mean() * abs(correct[inside].mean() - conf[inside].mean())
        assert check["overall"]["ece"] == pytest.approx(expected)

    def test_without_run_ids(self, fitted, data):
        *_, (vt, Yt, labt, _) = data
        check = fitted.classifier_calibration(vt, labt)
        assert check["near_boundary"] is None and check["overall"]["n_rows"] == len(vt)

    def test_needs_classifier(self, data):
        (v, Y, lab, ids), *_ = data
        keep = lab == "MS"
        s = EmulatorComponent(INPUTS, make_outputs().without("phase"), regressor=RF).fit(v[keep], Y[keep], ids[keep])
        with pytest.raises(TypeError, match="classifier"):
            s.classifier_calibration(v, lab)


class TestProbabilityCalibrationInComponent:
    @pytest.mark.parametrize("method", ["platt", "isotonic"])
    def test_fitted_and_used(self, data, method, tmp_path):
        s = fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF,
                                      probability_calibration=method, random_state=0), data)
        assert type(s.class_calibration).__name__ == "ProbabilityCalibration" and s.class_calibration.method == method
        *_, (vt, *_rest) = data
        cal, raw = s.predict(vt), s.predict(vt, calibrated=False)
        np.testing.assert_allclose(cal.probabilities.sum(1), 1)
        assert not np.allclose(cal.probabilities, raw.probabilities)
        assert s.summary()["probability_calibration"] == method
        loaded = EmulatorComponent.load(s.save(tmp_path / method))
        np.testing.assert_allclose(loaded.predict(vt).probabilities, cal.probabilities)

    def test_bad_options(self):
        with pytest.raises(ValueError, match="probability_calibration must be"):
            EmulatorComponent(INPUTS, make_outputs(), probability_calibration="beta")
        with pytest.raises(ValueError, match="probability_calibration_rows"):
            EmulatorComponent(INPUTS, make_outputs(), probability_calibration_rows="edges")
        with pytest.raises(ValueError, match="boundary_window"):
            EmulatorComponent(INPUTS, make_outputs(), boundary_window=0)

    def test_boundary_rows(self, data):
        _, (vv, Yv, labv, idsv), _ = data
        s = fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, probability_calibration="platt",
                                      probability_calibration_rows="boundary", random_state=0), data, test=False)
        # the calibration equals a fit on the near-boundary calibration rows alone
        half = s._calibration_half(idsv)
        near = s._near_boundary_rows(s.class_output.to_index(labv), idsv, 2) & half
        p = s.classifier.predict_proba(s.inputs.encode(vv[near]))
        expected = ProbabilityCalibration.fit(p, s.class_output.to_index(labv[near]), "platt")
        assert s.class_calibration.maps == expected.maps

    def test_boundary_rows_fall_back(self, rows):
        # single-row runs have no tracks, so no rows are near a boundary
        (v, Y, lab), (vv, Yv, labv), _ = rows
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, probability_calibration="isotonic",
                              probability_calibration_rows="boundary", random_state=0)
        with pytest.warns(EmulatorWarning, match="near class boundaries"):
            s.fit(v, Y, None, lab, vv, Yv, labv, None)
        assert s.class_calibration is not None


# ----------------------------------------------------------------------
# A classifier plus a single regressor set
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def single(data):
    return fit_all(EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, single_regressor_set=True,
                                     random_state=0), data)


class TestSingleRegressorSet:
    def test_one_set_covers_classes_with_outputs(self, single):
        assert set(single.regressor_sets) == {None}
        assert single.covered == {0: None, 1: None}
        assert single.fitted_classes == ("MS", "RGB") and single.classes_without_outputs == {"post": ["logL", "R"]}
        # trained on the rows of both classes together
        assert single.regressor_sets[None].n_rows == 150 * 8 and single.regressor_sets[None].n_runs == 150

    def test_routing(self, single, data):
        *_, (vt, Yt, labt, _) = data
        p = single.predict(vt)
        assert np.all(p.has_regressor == (p.class_label != "post"))
        z, _ = single.regressor_sets[None].regressor.predict_moments(single.inputs.encode(vt))
        ok = p.has_regressor
        np.testing.assert_allclose(p.mean[ok], single.outputs.denormalize(z, single.regressor_sets[None].scalings)[ok])
        q = single.predict(vt, classes="MS")
        np.testing.assert_allclose(q.mean[ok], p.mean[ok])  # every covered class uses the same set
        with pytest.raises(ValueError, match="no regressor"):
            single.predict(vt, classes="post")

    def test_reports(self, single):
        r = single.test_report
        assert set(r["regression"]) == {"MS", "RGB"}  # per class, from the one set
        assert "boundaries" not in r and "boundary_consistency" not in r
        assert [c["class"] for c in r["correlation_check"]] == ["all"]
        assert r["distance_check"][0]["n_rows"] == 320  # MS and RGB test rows
        assert single.summary()["single_regressor_set"] is True

    def test_boundary_functions_refuse(self, single, data):
        *_, (vt, Yt, labt, idst) = data
        with pytest.raises(TypeError, match="same expert"):
            single.boundary_crossings(vt, labt, idst)
        with pytest.raises(TypeError, match="same expert"):
            single.boundary_consistency(vt, labt, idst, [["MS", "RGB"]])

    def test_between_expert_variance_is_zero(self, single, data):
        *_, (vt, *_rest) = data
        v = single.predict(vt, expert_disagreement=True).between_expert_variance
        assert np.all(v[np.isfinite(v)] == 0)

    def test_regress_classes_and_min_runs(self, data):
        (v, Y, lab, ids), *_ = data
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, single_regressor_set=True,
                              regress_classes=["RGB"]).fit(v, Y, ids, lab)
        assert s.covered == {1: None} and s.regressor_sets[None].n_rows == 150 * 3
        s = EmulatorComponent(INPUTS, make_outputs(), regressor=RF, classifier=RF, single_regressor_set=True,
                              min_runs=151)
        with pytest.warns(EmulatorWarning, match="together"):
            s.fit(v, Y, ids, lab)
        assert s.regressor_sets == {} and s.skipped_classes == {"MS": 150, "RGB": 150}

    def test_needs_classifier(self):
        with pytest.raises(ValueError, match="needs a classifier"):
            EmulatorComponent(INPUTS, make_outputs(), classifier=None, single_regressor_set=True)

    def test_round_trip(self, single, data, tmp_path):
        *_, (vt, *_rest) = data
        loaded = EmulatorComponent.load(single.save(tmp_path / "single_set"))
        assert loaded.single_regressor_set and loaded.covered == {0: None, 1: None}
        np.testing.assert_allclose(loaded.predict(vt).mean, single.predict(vt).mean, equal_nan=True)
