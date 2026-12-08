"""pytest suite for ale.parameter_map.ParameterMap."""

import copy
import json
import math
import pickle
import warnings

import numpy as np
import pytest

from ale.parameter import Parameter
from ale.parameter_set import ParameterSet
from ale.parameter_map import ParameterMap
import _test_priors as helpers


@pytest.fixture
def mass():
    return Parameter("mass", 0.7, 2.25)


@pytest.fixture
def metallicity():
    return Parameter("Z", 1e-4, 4e-2, log_space=True)


@pytest.fixture
def y_p():
    return Parameter("Y_p", 0.24, 0.26, prior="gaussian", prior_kwargs={"central_value": 0.2485, "central_err": 0.002})


@pytest.fixture
def slope():
    return Parameter("dYdZ", 1.0, 2.0, prior="gaussian", prior_kwargs={"central_value": 1.5, "central_err": 0.2})


@pytest.fixture
def helium_y():
    return Parameter("Y", 0.24, 0.30)


@pytest.fixture
def age():
    return Parameter("age", 1e8, 1.4e10, log_space=True)


@pytest.fixture
def fixed_slope_map(mass, metallicity, y_p, helium_y):
    return ParameterMap(ParameterSet([mass, metallicity, y_p]), ParameterSet([mass, metallicity, helium_y]),
                        derived={"Y": helpers.helium})


@pytest.fixture
def free_slope_map(mass, metallicity, y_p, slope, helium_y, age):
    return ParameterMap(ParameterSet([mass, metallicity, age, y_p, slope]),
                        ParameterSet([mass, metallicity, age, helium_y]),
                        derived={"Y": helpers.helium})


# ----------------------------------------------------------------------
# Construction
# ----------------------------------------------------------------------

class TestConstruction:
    def test_description(self, free_slope_map):
        assert free_slope_map.derived_names == ("Y",)
        assert free_slope_map.passthrough_names == ("mass", "Z", "age")
        assert free_slope_map.inputs_of("Y") == ("Y_p", "Z", "dYdZ")  # dYdZ is a source parameter here

    def test_default_argument_is_a_constant_when_not_in_source(self, fixed_slope_map):
        assert fixed_slope_map.inputs_of("Y") == ("Y_p", "Z")

    def test_identity_map_without_derived(self, mass, metallicity):
        ps = ParameterSet([mass, metallicity])
        m = ParameterMap(ps, ps)
        values = ps.sample(10, rng=0)
        np.testing.assert_array_equal(m.map(values), values)

    def test_target_may_reorder_and_drop_source_columns(self, mass, metallicity, y_p):
        m = ParameterMap(ParameterSet([mass, metallicity, y_p]), ParameterSet([metallicity, mass]))
        values = m.source.sample(4, rng=1)
        np.testing.assert_array_equal(m.map(values), values[:, [1, 0]])

    def test_missing_target_parameter(self, fixed_slope_map, mass, metallicity, helium_y):
        with pytest.raises(ValueError, match="neither source parameters nor derived"):
            ParameterMap(ParameterSet([mass, metallicity]), ParameterSet([mass, metallicity, helium_y]))

    def test_derived_not_in_target(self, mass, metallicity):
        ps = ParameterSet([mass, metallicity])
        with pytest.raises(ValueError, match="not in the target set"):
            ParameterMap(ps, ps, derived={"Y": helpers.helium})

    def test_derived_also_in_source(self, mass, helium_y):
        ps = ParameterSet([mass, helium_y])
        with pytest.raises(ValueError, match="both source parameters and derived"):
            ParameterMap(ps, ps, derived={"Y": lambda mass: mass})

    def test_kind_must_match_for_pass_through(self, mass):
        source = ParameterSet([mass, Parameter("net", categories=["a", "b"])])
        target = ParameterSet([mass, Parameter("net", discrete_steps=[1, 2])])
        with pytest.raises(ValueError, match="categorical in the source but discrete"):
            ParameterMap(source, target)

    @pytest.mark.parametrize("func, match", [
        (lambda Y_p, unknown: Y_p, "not a source parameter"),
        (lambda *args: args[0], r"\*args or \*\*kwargs"),
        (lambda **kwargs: 0.25, r"\*args or \*\*kwargs"),
        (lambda constant=0.25: constant, "uses no source parameters"),
        (np.exp, "no inspectable signature|positional-only|not a source parameter"),
        ("not callable", "not callable"),
    ])
    def test_bad_functions(self, mass, metallicity, y_p, helium_y, func, match):
        with pytest.raises((ValueError, TypeError), match=match):
            ParameterMap(ParameterSet([mass, metallicity, y_p]), ParameterSet([mass, helium_y]), derived={"Y": func})

    def test_not_parameter_sets(self, mass):
        with pytest.raises(TypeError, match="ParameterSets"):
            ParameterMap([mass], ParameterSet([mass]))


# ----------------------------------------------------------------------
# Mapping
# ----------------------------------------------------------------------

class TestMap:
    def test_derived_values(self, fixed_slope_map):
        values = fixed_slope_map.source.sample(50, rng=2)
        mapped = fixed_slope_map.map(values)
        np.testing.assert_allclose(mapped[:, 2], values[:, 2] + 1.5 * values[:, 1])
        np.testing.assert_array_equal(mapped[:, :2], values[:, :2])

    def test_free_slope_is_used(self, free_slope_map):
        values = free_slope_map.source.sample(20, rng=3)
        mapped = free_slope_map.map(values)
        np.testing.assert_allclose(mapped[:, 3], values[:, 3] + values[:, 4] * values[:, 1])

    def test_call_and_single_point(self, fixed_slope_map):
        point = np.array([1.0, 0.01, 0.25])
        np.testing.assert_allclose(fixed_slope_map(point), [1.0, 0.01, 0.265])
        assert fixed_slope_map.map(point).shape == (3,)

    def test_wrong_column_count(self, fixed_slope_map):
        with pytest.raises(ValueError, match="columns"):
            fixed_slope_map.map(np.zeros((2, 4)))

    def test_scalar_result_is_broadcast(self, mass, metallicity, helium_y):
        m = ParameterMap(ParameterSet([mass, metallicity]), ParameterSet([mass, helium_y]),
                         derived={"Y": lambda Z: 0.25})
        np.testing.assert_allclose(m.map(m.source.sample(3, rng=4))[:, 1], 0.25)

    def test_wrong_result_length(self, mass, metallicity, helium_y):
        m = ParameterMap(ParameterSet([mass, metallicity]), ParameterSet([mass, helium_y]),
                         derived={"Y": lambda Z: np.array([0.25, 0.26])})
        with pytest.raises(ValueError, match="one value per point"):
            m.map(m.source.sample(5, rng=5))

    def test_categorical_pass_through_and_derived(self, mass):
        net = Parameter("net", categories=["basic", "mesa_49"])
        source = ParameterSet([mass, net])
        target = ParameterSet([net, mass, Parameter("net_copy", categories=["basic", "mesa_49"])])
        m = ParameterMap(source, target, derived={"net_copy": helpers.network_label})
        values = np.array([[1.0, "basic"], [2.0, "mesa_49"]], dtype=object)
        mapped = m.map(values)
        assert mapped.dtype == object
        assert mapped.tolist() == [["basic", 1.0, "basic"], ["mesa_49", 2.0, "mesa_49"]]


# ----------------------------------------------------------------------
# Validity and prior
# ----------------------------------------------------------------------

class TestValidityAndPrior:
    def test_derived_outside_target_bounds_is_invalid(self, fixed_slope_map):
        # Y = 0.25 + 1.5 * 0.04 = 0.31 > 0.30, so the second point is invalid
        values = np.array([[1.0, 0.01, 0.25], [1.0, 0.04, 0.25]])
        np.testing.assert_array_equal(fixed_slope_map.valid(values), [True, False])
        assert fixed_slope_map.valid(values[1]) is False

    def test_log_prior_is_source_prior_where_valid(self, fixed_slope_map):
        values = fixed_slope_map.source.sample(200, rng=6)
        expected = fixed_slope_map.source.log_prior(values)
        expected[~fixed_slope_map.valid(values)] = -np.inf
        np.testing.assert_array_equal(fixed_slope_map.log_prior(values), expected)

    def test_log_prior_single_point(self, fixed_slope_map):
        good, bad = np.array([1.0, 0.01, 0.25]), np.array([1.0, 0.04, 0.25])
        assert fixed_slope_map.log_prior(good) == pytest.approx(fixed_slope_map.source.log_prior(good))
        assert fixed_slope_map.log_prior(bad) == -np.inf

    def test_log_prior_with_partial_override(self, fixed_slope_map):
        values = np.array([[1.0, 0.01, 0.25]])
        assert fixed_slope_map.log_prior(values, uniform_override="Y_p")[0] == pytest.approx(
            fixed_slope_map.source.log_prior(values, uniform_override="Y_p")[0])

    def test_out_of_source_bounds_not_mapped(self):
        # points already impossible under the source prior are not passed to the functions
        calls = []
        def recording(a):
            calls.append(len(a))
            return a
        source = ParameterSet([Parameter("a", 0, 1)])
        target = ParameterSet([Parameter("b", 0, 1)])
        m = ParameterMap(source, target, derived={"b": recording})
        out = m.log_prior(np.array([[0.5], [2.0], [0.2]]))
        assert calls == [2] and out[1] == -np.inf

    def test_sampling_y_p_and_z_gives_the_derived_y_posterior(self, fixed_slope_map):
        # transform the source samples: Y = Y_p + 1.5 Z
        rng = np.random.default_rng(7)
        y_p = rng.normal(0.2485, 0.002, 20_000)
        z = 10 ** rng.uniform(-4, math.log10(4e-2), 20_000)
        y = fixed_slope_map.map(np.column_stack([np.full_like(z, 1.0), z, y_p]))[:, 2]
        np.testing.assert_allclose(y, y_p + 1.5 * z)
        assert y.mean() == pytest.approx(y_p.mean() + 1.5 * z.mean(), rel=1e-12)


# ----------------------------------------------------------------------
# Immutability, copying, saving
# ----------------------------------------------------------------------

class TestImmutabilityAndSaving:
    def test_cannot_be_changed(self, fixed_slope_map):
        with pytest.raises(AttributeError, match="cannot be changed"):
            fixed_slope_map._target = None

    def test_derived_property_is_a_copy(self, fixed_slope_map):
        fixed_slope_map.derived["Y"] = None
        assert fixed_slope_map.derived["Y"] is helpers.helium

    def test_copy_and_pickle(self, free_slope_map):
        for other in (copy.deepcopy(free_slope_map), pickle.loads(pickle.dumps(free_slope_map))):
            assert other == free_slope_map
            values = free_slope_map.source.sample(5, rng=8)
            np.testing.assert_array_equal(other.map(values), free_slope_map.map(values))

    def test_hashable(self, fixed_slope_map):
        assert {fixed_slope_map: 1}[fixed_slope_map] == 1

    def test_round_trip(self, free_slope_map, tmp_path):
        path = free_slope_map.save_parameter_map(tmp_path, name="helium")
        assert path == str(tmp_path / "helium.param_map")
        loaded = ParameterMap.read_parameter_map(path)
        assert loaded == free_slope_map
        with open(path) as f:
            data = json.load(f)
        assert data["format_version"] == 1 and data["derived"]["Y"]["qualname"] == "helium"

    def test_lambda_warns_on_save_and_fails_on_load(self, mass, metallicity, helium_y, tmp_path):
        m = ParameterMap(ParameterSet([mass, metallicity]), ParameterSet([mass, helium_y]),
                         derived={"Y": lambda Z: 0.25 + Z})
        with pytest.warns(UserWarning, match="cannot be restored"):
            path = m.save_parameter_map(tmp_path)
        with pytest.raises(ValueError, match="Could not import"):
            ParameterMap.read_parameter_map(path)

    def test_unsupported_and_non_json(self, tmp_path):
        bad = tmp_path / "bad.param_map"
        bad.write_text(json.dumps({"format_version": 7}))
        with pytest.raises(ValueError, match="Unsupported parameter-map format_version"):
            ParameterMap.read_parameter_map(bad)
        bad.write_bytes(bytes(range(128, 256)))
        with pytest.raises(ValueError, match="not a JSON parameter-map file"):
            ParameterMap.read_parameter_map(bad)


class TestCheckedColumns:
    def test_narrower_pass_through_target_is_still_checked(self, mass, metallicity):
        narrow = mass.replace(upper=1.5)
        m = ParameterMap(ParameterSet([mass, metallicity]), ParameterSet([narrow, metallicity]))
        values = np.array([[1.0, 1e-3], [2.0, 1e-3]])
        assert np.isfinite(m.log_prior(values)[0]) and m.log_prior(values)[1] == -np.inf
        np.testing.assert_array_equal(m.valid(values), [True, False])

    def test_identical_pass_through_columns_are_not_rechecked(self, fixed_slope_map):
        assert fixed_slope_map._checked == (2,)  # only the derived Y column

    def test_log_prior_agrees_with_valid(self, free_slope_map):
        values = free_slope_map.source.sample(500, rng=9)
        lp = free_slope_map.log_prior(values)
        source_ok = np.isfinite(free_slope_map.source.log_prior(values))
        np.testing.assert_array_equal(np.isfinite(lp), source_ok & free_slope_map.valid(values))
