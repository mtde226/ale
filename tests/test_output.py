"""pytest suite for ale.output (Output, OutputScaling) and ale.output_set (OutputSet)."""

import copy
import dataclasses
import json
import math
import pickle

import numpy as np
import pytest

from ale.output import Output, OutputScaling
from ale.output_set import OutputSet


@pytest.fixture
def magnitude():
    return Output("I_mag")


@pytest.fixture
def luminosity():
    return Output("L", log_space=True, lower=0.0)


@pytest.fixture
def flag():
    return Output("flag", categories=[0, 1, 2])


@pytest.fixture
def outputs(magnitude, luminosity, flag):
    return OutputSet([magnitude, Output("V_I", scaling="minmax"), flag, luminosity])


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return np.column_stack([rng.normal(5, 2, 200), rng.normal(1, 0.3, 200), 10 ** rng.uniform(-1, 3, 200)])


# ----------------------------------------------------------------------
# Output construction
# ----------------------------------------------------------------------

class TestOutputConstruction:
    def test_kind_inferred(self, magnitude, flag):
        assert magnitude.kind == "continuous" and magnitude.is_continuous
        assert flag.kind == "categorical" and flag.is_categorical

    def test_defaults(self, magnitude):
        assert (magnitude.log_space, magnitude.scaling, magnitude.lower, magnitude.upper) == \
               (False, "standard", None, None)

    def test_case_insensitive_kind_and_scaling(self):
        o = Output("a", kind="Continuous", scaling="MinMax")
        assert (o.kind, o.scaling) == ("continuous", "minmax")

    @pytest.mark.parametrize("kwargs, match", [
        ({"name": ""}, "needs a name"),
        ({"name": "a", "kind": "ordinal"}, "kind must be one of"),
        ({"name": "a", "scaling": "robust"}, "scaling must be one of"),
        ({"name": "a", "lower": 2, "upper": 1}, "must be below"),
        ({"name": "a", "lower": float("nan")}, "NaN"),
        ({"name": "a", "log_space": True, "lower": -1}, "negative lower limit"),
        ({"name": "a", "kind": "continuous", "categories": [0, 1]}, "categories are for categorical"),
        ({"name": "a", "kind": "categorical"}, "needs categories"),
        ({"name": "a", "categories": [0, 1], "log_space": True}, "log_space does not apply"),
        ({"name": "a", "categories": [0, 1], "lower": 0}, "limits do not apply"),
    ])
    def test_invalid(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            Output(**kwargs)

    def test_categorical_labels_checked_like_parameters(self):
        with pytest.raises(TypeError, match="same type"):
            Output("a", categories=["x", 1])

    def test_no_acceptable_field(self):
        # which classes get regressors is decided by the data, and which an analysis accepts by the analysis
        with pytest.raises(TypeError):
            Output("a", categories=["x", "y"], acceptable=["x"])
        assert not hasattr(Output("a", categories=["x", "y"]), "acceptable")

    def test_immutable(self, magnitude, flag):
        with pytest.raises(dataclasses.FrozenInstanceError):
            magnitude.scaling = "none"
        assert isinstance(flag.categories, tuple)
        with pytest.raises(dataclasses.FrozenInstanceError):
            flag.categories = (0, 1)

    def test_equality_hash_copy_pickle(self, luminosity, flag):
        for o in (luminosity, flag):
            assert o == copy.deepcopy(o) == pickle.loads(pickle.dumps(o))
            assert {o: 1}[pickle.loads(pickle.dumps(o))] == 1
        assert luminosity != Output("L", log_space=True)


# ----------------------------------------------------------------------
# Continuous outputs
# ----------------------------------------------------------------------

class TestContinuous:
    def test_transform(self, magnitude, luminosity):
        np.testing.assert_array_equal(magnitude.transform([1.0, -2.0]), [1.0, -2.0])
        np.testing.assert_allclose(luminosity.transform([1.0, 100.0]), [0.0, 2.0])
        np.testing.assert_allclose(luminosity.inverse_transform([0.0, 2.0]), [1.0, 100.0])

    def test_log_space_needs_positive_values(self, luminosity):
        with pytest.raises(ValueError, match="2 value"):
            luminosity.transform([1.0, 0.0, -3.0])

    def test_standard_scaling(self, magnitude):
        y = np.random.default_rng(1).normal(5, 2, 500)
        s = magnitude.fit_scaling(y)
        z = magnitude.normalize(y, s)
        assert (s.method, s.n) == ("standard", 500)
        assert z.mean() == pytest.approx(0, abs=1e-12) and z.std() == pytest.approx(1)

    def test_minmax_scaling(self):
        o = Output("a", scaling="minmax")
        y = np.array([2.0, 4.0, 3.0])
        s = o.fit_scaling(y)
        np.testing.assert_allclose(o.normalize(y, s), [0.0, 1.0, 0.5])

    def test_no_scaling(self):
        o = Output("a", scaling="none")
        s = o.fit_scaling([5.0, 7.0])
        assert (s.offset, s.scale) == (0.0, 1.0)
        np.testing.assert_array_equal(o.normalize([5.0, 7.0], s), [5.0, 7.0])

    def test_log_space_scaling_works_in_log10(self, luminosity):
        y = 10 ** np.random.default_rng(2).normal(1.0, 0.5, 1000)
        s = luminosity.fit_scaling(y)
        assert s.offset == pytest.approx(np.log10(y).mean()) and s.scale == pytest.approx(np.log10(y).std())

    @pytest.mark.parametrize("make", [lambda: Output("a"), lambda: Output("a", log_space=True),
                                      lambda: Output("a", scaling="minmax")])
    def test_round_trip(self, make):
        o = make()
        y = 10 ** np.random.default_rng(3).uniform(-2, 2, 50)
        s = o.fit_scaling(y)
        np.testing.assert_allclose(o.denormalize(o.normalize(y, s), s), y, rtol=1e-12)

    def test_nans_ignored_when_fitting(self, magnitude):
        s = magnitude.fit_scaling([1.0, np.nan, 3.0])
        assert (s.offset, s.n) == (2.0, 2)

    def test_fit_needs_finite_values(self, magnitude):
        with pytest.raises(ValueError, match="at least one value"):
            magnitude.fit_scaling([np.nan, np.nan])
        with pytest.raises(ValueError, match="all finite"):
            magnitude.fit_scaling([1.0, np.inf])

    def test_constant_data_warns_and_uses_scale_one(self, magnitude):
        with pytest.warns(UserWarning, match="constant"):
            s = magnitude.fit_scaling([4.0, 4.0, 4.0])
        assert s.scale == 1.0 and magnitude.normalize([4.0], s)[0] == 0.0

    def test_std_conversion_is_exact(self, magnitude, luminosity):
        # a std in normalised units maps to the transformed space by the fitted scale
        for o in (magnitude, luminosity):
            y = 10 ** np.random.default_rng(4).uniform(0, 2, 2000)
            s = o.fit_scaling(y)
            z = o.normalize(y, s)
            spread_z = np.std(z)
            assert o.denormalize_std(spread_z, s) == pytest.approx(np.std(o.transform(y)))

    def test_samples_convert_with_denormalize(self, luminosity):
        s = OutputScaling(offset=1.0, scale=0.5, method="standard", n=10)
        samples_z = np.array([-1.0, 0.0, 1.0])
        np.testing.assert_allclose(luminosity.denormalize(samples_z, s), 10 ** np.array([0.5, 1.0, 1.5]))

    def test_within_limits(self, luminosity):
        np.testing.assert_array_equal(luminosity.within_limits([-1.0, 0.0, 5.0, np.nan]), [False, True, True, False])
        assert Output("a").within_limits(-1e30) is True

    def test_categorical_methods_rejected(self, magnitude):
        with pytest.raises(TypeError, match="only for categorical"):
            magnitude.to_index(0)

    def test_scaling_serialises(self):
        s = OutputScaling(1.5, 0.25, "standard", 12)
        assert OutputScaling.from_dict(json.loads(json.dumps(s.to_dict()))) == s


# ----------------------------------------------------------------------
# Categorical outputs
# ----------------------------------------------------------------------

class TestCategorical:
    def test_labels(self, flag):
        assert flag.num_classes == 3
        np.testing.assert_array_equal(flag.to_index([2, 0, 1]), [2, 0, 1])
        assert flag.from_index(1) == 1
        np.testing.assert_array_equal(flag.one_hot([2]), [[0, 0, 1]])

    def test_contains(self, flag):
        np.testing.assert_array_equal(flag.contains([0, 1, 2, 7]), [True, True, True, False])

    def test_string_labels(self):
        region = Output("region", categories=["MS", "RGB", "failed"])
        np.testing.assert_array_equal(region.to_index(np.array(["RGB", "failed"])), [1, 2])
        assert region.contains("MS") is True and region.contains("HB") is False

    def test_unknown_label_raises_for_index(self, flag):
        with pytest.raises(ValueError, match="unknown categories"):
            flag.to_index(5)

    def test_continuous_methods_rejected(self, flag):
        with pytest.raises(TypeError, match="only for continuous"):
            flag.fit_scaling([0, 1])
        assert flag.scaling == "none"


# ----------------------------------------------------------------------
# OutputSet
# ----------------------------------------------------------------------

class TestOutputSet:
    def test_order_and_roles(self, outputs, flag):
        assert outputs.names == ("I_mag", "V_I", "flag", "L")
        assert outputs.regression_names == ("I_mag", "V_I", "L")
        assert outputs.class_output is flag
        assert OutputSet([Output("a")]).class_output is None

    def test_lookup_and_containment(self, outputs, luminosity):
        assert outputs["L"] is luminosity and outputs[0].name == "I_mag" and outputs[1:3].names == ("V_I", "flag")
        assert "L" in outputs and luminosity in outputs and "Teff" not in outputs
        with pytest.raises(KeyError, match="outputs are"):
            outputs["Teff"]

    def test_validation(self, magnitude, flag):
        with pytest.raises(ValueError, match="duplicated"):
            OutputSet([magnitude, magnitude])
        with pytest.raises(ValueError, match="at most one categorical"):
            OutputSet([flag, Output("region", categories=["a", "b"])])
        with pytest.raises(TypeError, match="Output objects"):
            OutputSet(["I_mag"])

    def test_immutable_and_new_sets(self, outputs, magnitude):
        with pytest.raises(AttributeError, match="cannot be changed"):
            outputs._outputs = ()
        bigger = outputs.with_output(Output("Teff", log_space=True))
        assert bigger.names[-1] == "Teff" and len(outputs) == 4
        with pytest.raises(ValueError, match="replace=True"):
            outputs.with_output(Output("I_mag", scaling="none"))
        replaced = outputs.with_output(Output("I_mag", scaling="none"), replace=True)
        assert replaced.names == outputs.names and replaced["I_mag"].scaling == "none"
        assert outputs.without("flag").class_output is None
        assert outputs.subset(["L", "I_mag"]).regression_names == ("L", "I_mag")

    def test_group_scaling_round_trip(self, outputs, data):
        scalings = outputs.fit_scaling(data)
        assert [s.method for s in scalings] == ["standard", "minmax", "standard"]
        z = outputs.normalize(data, scalings)
        np.testing.assert_allclose(z[:, 0].mean(), 0, atol=1e-12)
        assert z[:, 1].min() == pytest.approx(0) and z[:, 1].max() == pytest.approx(1)
        np.testing.assert_allclose(outputs.denormalize(z, scalings), data, rtol=1e-12)

    def test_group_matches_per_output(self, outputs, data):
        scalings = outputs.fit_scaling(data)
        z = outputs.normalize(data, scalings)
        for j, (o, s) in enumerate(zip(outputs.regression_outputs, scalings)):
            np.testing.assert_allclose(z[:, j], o.normalize(data[:, j], s))
        std = outputs.denormalize_std(np.ones((2, 3)), scalings)
        np.testing.assert_allclose(std[0], [s.scale for s in scalings])

    def test_single_point(self, outputs, data):
        scalings = outputs.fit_scaling(data)
        assert outputs.normalize(data[0], scalings).shape == (3,)
        assert outputs.within_limits(data[0]) is True

    def test_within_limits(self, outputs, data):
        bad = data.copy()
        bad[3, 2] = -1.0
        np.testing.assert_array_equal(outputs.within_limits(bad)[2:5], [True, False, True])

    def test_wrong_shapes(self, outputs, data):
        with pytest.raises(ValueError, match="3 columns"):
            outputs.fit_scaling(data[:, :2])
        with pytest.raises(ValueError, match="one OutputScaling per regression output"):
            outputs.normalize(data, outputs.fit_scaling(data)[:2])

    def test_equality_hash_pickle(self, outputs):
        assert outputs == pickle.loads(pickle.dumps(outputs)) == copy.deepcopy(outputs)
        assert {outputs: 1}[copy.deepcopy(outputs)] == 1

    def test_save_load(self, outputs, tmp_path):
        path = outputs.save_output_set(tmp_path, name="stars")
        assert path == str(tmp_path / "stars.output_set")
        assert OutputSet.read_output_set(path) == outputs
        with open(path) as f:
            assert json.load(f)["format_version"] == 1

    def test_load_rejects_bad_files(self, tmp_path):
        bad = tmp_path / "bad.output_set"
        bad.write_text(json.dumps({"format_version": 9, "outputs": []}))
        with pytest.raises(ValueError, match="Unsupported output-set format_version"):
            OutputSet.read_output_set(bad)
        bad.write_bytes(bytes(range(128, 256)))
        with pytest.raises(ValueError, match="not a JSON output-set file"):
            OutputSet.read_output_set(bad)
