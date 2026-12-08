"""pytest suite for ale.parameter_set.ParameterSet."""

import copy
import json
import math
import pickle

import numpy as np
import pytest

from ale.parameter import Parameter
from ale.parameter_set import ParameterSet


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def mass():
    return Parameter("mass", 0.7, 2.25)


@pytest.fixture
def helium():
    return Parameter("helium", 0.2, 0.3, prior="gaussian", prior_kwargs={"central_value": 0.25, "central_err": 0.02})


@pytest.fixture
def metallicity():
    return Parameter("Z", 1e-4, 1e-2, log_space=True)


@pytest.fixture
def opacity():
    return Parameter("opacity", discrete_steps=[0.01, 0.1, 1.0], weights=[1, 2, 1])


@pytest.fixture
def network():
    return Parameter("net", categories=["basic", "approx21", "mesa_49"])


@pytest.fixture
def numeric(mass, helium, metallicity, opacity):
    return ParameterSet([mass, helium, metallicity, opacity])


@pytest.fixture
def mixed(mass, metallicity, opacity, network):
    return ParameterSet([mass, metallicity, opacity, network])


# ----------------------------------------------------------------------
# Construction and collection behaviour
# ----------------------------------------------------------------------

class TestConstruction:
    def test_order_names_kinds(self, mixed):
        assert mixed.names == ("mass", "Z", "opacity", "net")
        assert mixed.kinds == ("continuous", "continuous", "discrete", "categorical")
        assert len(mixed) == 4 and not mixed.is_numeric

    def test_accepts_any_iterable(self, mass, metallicity):
        assert ParameterSet(p for p in [mass, metallicity]).names == ("mass", "Z")

    def test_empty_set(self):
        ps = ParameterSet()
        assert len(ps) == 0 and ps.combinations() == [()]

    def test_duplicate_names_rejected(self, mass):
        with pytest.raises(ValueError, match="duplicated: \\['mass'\\]"):
            ParameterSet([mass, mass.replace(upper=3.0)])

    def test_non_parameters_rejected(self):
        with pytest.raises(TypeError, match="Parameter objects"):
            ParameterSet(["mass"])

    def test_unnamed_or_blank_parameters_rejected(self):
        with pytest.raises(ValueError, match="needs a name"):
            ParameterSet([Parameter(lower=0, upper=1)])
        with pytest.raises(ValueError, match="no bounds, steps or categories"):
            ParameterSet([Parameter("blank")])

    def test_iteration_yields_parameters(self, mixed, mass):
        assert list(mixed)[0] is mass and all(isinstance(p, Parameter) for p in mixed)

    def test_lookup(self, mixed, opacity):
        assert mixed["opacity"] is opacity and mixed[2] is opacity and mixed[-1].name == "net"
        assert mixed.index("net") == 3
        np.testing.assert_array_equal(mixed.column_indices(["net", "mass"]), [3, 0])
        assert mixed[1:3].names == ("Z", "opacity")

    def test_unknown_name_lists_names(self, mixed):
        with pytest.raises(KeyError, match="parameters are"):
            mixed["age"]

    def test_contains_by_name_or_parameter(self, mixed, mass):
        assert "mass" in mixed and mass in mixed
        assert "age" not in mixed and mass.replace(upper=3.0) not in mixed


class TestImmutability:
    def test_cannot_set_attributes(self, mixed):
        with pytest.raises(AttributeError, match="cannot be changed"):
            mixed._parameters = ()
        with pytest.raises(AttributeError):
            mixed.extra = 1

    def test_parameters_is_a_tuple(self, mixed):
        assert isinstance(mixed.parameters, tuple)

    def test_with_parameter_appends(self, numeric):
        age = Parameter("age", 0.0, 14e9)
        bigger = numeric.with_parameter(age)
        assert bigger.names[-1] == "age" and len(numeric) == 4

    def test_with_parameter_replace_keeps_column(self, numeric, mass):
        with pytest.raises(ValueError, match="replace=True"):
            numeric.with_parameter(mass.replace(upper=3.0))
        replaced = numeric.with_parameter(mass.replace(upper=3.0), replace=True)
        assert replaced.index("mass") == 0 and replaced["mass"].upper == 3.0
        assert numeric["mass"].upper == 2.25

    def test_without_and_subset(self, mixed):
        assert mixed.without("Z", "net").names == ("mass", "opacity")
        assert mixed.subset(["net", "mass"]).names == ("net", "mass")
        with pytest.raises(KeyError):
            mixed.without("age")

    def test_numeric_and_categorical(self, mixed):
        assert mixed.numeric().names == ("mass", "Z", "opacity") and mixed.numeric().is_numeric
        assert mixed.categorical().names == ("net",)

    def test_equality_is_order_sensitive_and_hashable(self, mass, metallicity):
        a, b = ParameterSet([mass, metallicity]), ParameterSet([metallicity, mass])
        assert a == ParameterSet([mass, metallicity]) and a != b
        assert {a: 1}[ParameterSet([mass, metallicity])] == 1

    def test_copy_and_pickle(self, mixed):
        for other in (copy.deepcopy(mixed), pickle.loads(pickle.dumps(mixed))):
            assert other == mixed

    def test_str_and_repr(self, mixed):
        assert "Parameter Name: net" in str(mixed) and repr(mixed).startswith("ParameterSet([")


# ----------------------------------------------------------------------
# Combinations
# ----------------------------------------------------------------------

def test_combinations(mass):
    ps = ParameterSet([Parameter("net", categories=["a", "b"]), mass, Parameter("opac", categories=["OPAL", "OP"])])
    assert ps.combinations() == [("a", "OPAL"), ("a", "OP"), ("b", "OPAL"), ("b", "OP")]
    assert ParameterSet([mass]).combinations() == [()]


# ----------------------------------------------------------------------
# log_prior
# ----------------------------------------------------------------------

class TestLogPrior:
    def test_sum_of_column_priors(self, numeric):
        values = numeric.sample(50, rng=1)
        expected = sum(p.log_prior(values[:, j]) for j, p in enumerate(numeric))
        np.testing.assert_allclose(numeric.log_prior(values), expected)

    def test_mixed_object_array(self, mixed):
        values = mixed.sample(30, rng=2)
        assert values.dtype == object
        expected = sum(p.log_prior(values[:, j] if p.is_categorical else values[:, j].astype(float))
                       for j, p in enumerate(mixed))
        np.testing.assert_allclose(mixed.log_prior(values), expected)

    def test_single_point_forms_agree(self, mixed):
        values = mixed.sample(5, rng=3)
        batch = mixed.log_prior(values)
        for i in range(5):
            assert mixed.log_prior(values[i]) == pytest.approx(batch[i])
            assert mixed.log_prior(list(values[i])) == pytest.approx(batch[i])
        assert type(mixed.log_prior(values[0])) is float

    def test_any_impossible_value_gives_minus_inf(self, mixed):
        good = [1.3, 1e-3, 0.1, "basic"]
        for j, bad in enumerate([5.0, 1.0, 2.0, "nope"]):  # each outside its parameter's allowed values
            point = list(good)
            point[j] = bad
            assert mixed.log_prior(point) == -np.inf
            assert mixed.log_prior(np.array([point], dtype=object))[0] == -np.inf

    def test_override_all(self, numeric):
        values = numeric.sample(10, rng=4)
        expected = sum(p.log_prior(values[:, j], uniform_override=True) for j, p in enumerate(numeric))
        np.testing.assert_allclose(numeric.log_prior(values, uniform_override=True), expected)

    def test_partial_override(self, numeric, helium, opacity):
        values = numeric.sample(10, rng=5)
        full = numeric.log_prior(values)
        partial = numeric.log_prior(values, uniform_override=["helium"])
        col = numeric.index("helium")
        np.testing.assert_allclose(
            partial - full,
            helium.log_prior(values[:, col], uniform_override=True) - helium.log_prior(values[:, col]),
        )
        # a single name works as a string too
        np.testing.assert_allclose(numeric.log_prior(values, uniform_override="helium"), partial)
        # and the single-point path honours it
        assert numeric.log_prior(values[0], uniform_override="helium") == pytest.approx(partial[0])

    def test_override_unknown_name(self, numeric):
        with pytest.raises(KeyError, match="not in the set"):
            numeric.log_prior(numeric.center(), uniform_override=["age"])

    def test_wrong_number_of_columns(self, numeric):
        with pytest.raises(ValueError, match="columns"):
            numeric.log_prior(np.zeros((3, 2)))
        with pytest.raises(ValueError, match="columns"):
            numeric.log_prior([1.0, 2.0])

    def test_three_dimensional_input_rejected(self, numeric):
        with pytest.raises(ValueError, match="1-D .* or 2-D"):
            numeric.log_prior(np.zeros((2, 2, 4)))

    def test_mixed_list_numbers_not_turned_into_text(self):
        ps = ParameterSet([Parameter("n", categories=[1, 2]), Parameter("c", categories=["1", "2"])])
        assert ps.log_prior([[1, "1"]])[0] == pytest.approx(2 * math.log(0.5))
        assert ps.log_prior([["1", 1]])[0] == -np.inf


# ----------------------------------------------------------------------
# contains, snap, unit mapping
# ----------------------------------------------------------------------

class TestOtherGroupActions:
    def test_discrete_between_steps_scores_but_is_not_contained(self, mixed):
        point = [1.3, 1e-3, 0.2, "basic"]  # 0.2 lies between the steps 0.1 and 1.0
        assert np.isfinite(mixed.log_prior(point)) and not mixed.contains(point)
        assert mixed.log_prior(point) == pytest.approx(mixed.log_prior(mixed.snap(point)))

    def test_contains(self, mixed):
        values = np.array([[1.3, 1e-3, 0.1, "basic"], [1.3, 1e-3, 0.2, "basic"], [9.0, 1e-3, 0.1, "x"]], dtype=object)
        np.testing.assert_array_equal(mixed.contains(values), [True, False, False])
        assert mixed.contains(values[0]) is True

    def test_snap(self, mixed):
        values = np.array([[5.0, 1e-6, 0.2, "basic"]], dtype=object)
        snapped = mixed.snap(values)
        assert list(snapped[0]) == [2.25, 1e-4, 0.1, "basic"]
        assert mixed.contains(snapped).all()

    def test_snap_unknown_label_raises(self, mixed):
        with pytest.raises(ValueError, match="unknown labels"):
            mixed.snap([1.0, 1e-3, 0.1, "nope"])

    def test_snap_numeric_returns_floats(self, numeric):
        assert numeric.snap(numeric.center()).dtype == float

    def test_unit_round_trip(self, mixed):
        values = mixed.sample(40, rng=6)
        unit = mixed.to_unit(values)
        assert unit.dtype == float and unit.shape == (40, 4) and ((unit >= 0) & (unit <= 1)).all()
        back = mixed.from_unit(unit)
        np.testing.assert_allclose(back[:, :3].astype(float), values[:, :3].astype(float))
        assert list(back[:, 3]) == list(values[:, 3])

    def test_from_unit_numeric_is_float(self, numeric):
        assert numeric.from_unit(np.full((2, 4), 0.5)).dtype == float

    def test_from_unit_single_point(self, mixed):
        point = mixed.from_unit([0.0, 1.0, 0.0, 0.99])
        assert list(point) == [0.7, 1e-2, 0.01, "mesa_49"]

    def test_from_unit_checks_columns_and_range(self, mixed):
        with pytest.raises(ValueError, match="columns"):
            mixed.from_unit(np.zeros((2, 3)))
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            mixed.from_unit([0.5, 0.5, 0.5, 1.5])

    def test_bounds(self, numeric, mixed):
        np.testing.assert_array_equal(numeric.bounds(), [[0.7, 2.25], [0.2, 0.3], [1e-4, 1e-2], [0.01, 1.0]])
        with pytest.raises(TypeError, match="numeric\\(\\).bounds"):
            mixed.bounds()

    def test_center(self, mixed):
        center = mixed.center()
        assert center[0] == pytest.approx(1.475)
        assert center[1] == pytest.approx(1e-3)        # geometric midpoint for log spacing
        assert center[2] == 0.1 and center[3] == "approx21"
        assert mixed.contains(center)

    def test_center_with_infinite_bounds(self):
        ps = ParameterSet([Parameter("a", 0, None), Parameter("b", None, 5), Parameter("c", kind="continuous")])
        np.testing.assert_array_equal(ps.center(), [0.0, 5.0, 0.0])


# ----------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------

class TestSampling:
    @pytest.mark.parametrize("method", ["random", "lhs", "sobol", "halton"])
    def test_samples_are_allowed_and_reproducible(self, mixed, method):
        n = 64
        a = mixed.sample(n, method=method, rng=7)
        b = mixed.sample(n, method=method, rng=7)
        assert a.shape == (n, 4) and mixed.contains(a).all()
        assert (a == b).all()
        assert not (a == mixed.sample(n, method=method, rng=8)).all()

    def test_unit_samples_in_box(self, numeric):
        u = numeric.sample_unit(128, method="sobol", rng=0)
        assert u.shape == (128, 4) and ((u >= 0) & (u < 1)).all()

    def test_lhs_stratifies_every_column(self, numeric):
        n = 50
        u = numeric.sample_unit(n, method="lhs", rng=1)
        for j in range(u.shape[1]):
            np.testing.assert_array_equal(np.sort(np.floor(u[:, j] * n)), np.arange(n))

    def test_options_passed_to_engine(self, numeric):
        a = numeric.sample_unit(16, method="lhs", rng=2, optimization="random-cd")
        assert a.shape == (16, 4)
        with pytest.raises(TypeError):
            numeric.sample_unit(16, method="random", scramble=False)

    def test_log_space_column_is_uniform_in_log(self, metallicity):
        z = ParameterSet([metallicity]).sample(20_000, rng=3)[:, 0]
        counts, _ = np.histogram(np.log10(z), bins=4, range=(-4, -2))
        np.testing.assert_allclose(counts / z.size, 0.25, atol=0.02)

    def test_discrete_by_region_width_categorical_equal(self, opacity, network):
        values = ParameterSet([opacity, network]).sample(30_000, rng=4)
        steps, counts = np.unique(values[:, 0].astype(float), return_counts=True)
        widths = opacity.probabilities(uniform_override=True)
        np.testing.assert_allclose(counts / values.shape[0], widths, atol=0.01)
        _, counts = np.unique(values[:, 1].astype(str), return_counts=True)
        np.testing.assert_allclose(counts / values.shape[0], 1 / 3, atol=0.01)

    def test_bad_arguments(self, numeric):
        with pytest.raises(ValueError, match="Unknown sampling method"):
            numeric.sample(10, method="mcmc")
        with pytest.raises(ValueError, match="positive integer"):
            numeric.sample(0)

    def test_infinite_bounds_cannot_be_sampled(self):
        with pytest.raises(ValueError, match="finite"):
            ParameterSet([Parameter("a", 0, None)]).sample(5)


class TestGrid:
    def test_full_factorial(self, mass, metallicity, opacity, network):
        ps = ParameterSet([mass, metallicity, opacity, network])
        grid = ps.grid({"mass": 2, "Z": 3})
        assert grid.shape == (2 * 3 * 3 * 3, 4)
        assert sorted(set(grid[:, 0].astype(float))) == [0.7, 2.25]
        np.testing.assert_allclose(sorted(set(grid[:, 1].astype(float))), [1e-4, 1e-3, 1e-2])
        assert set(grid[:, 3]) == {"basic", "approx21", "mesa_49"}
        # every combination appears exactly once
        assert len({tuple(row) for row in grid.tolist()}) == grid.shape[0]

    def test_first_parameter_varies_slowest(self, mass, metallicity):
        grid = ParameterSet([mass, metallicity]).grid(2)
        np.testing.assert_allclose(grid, [[0.7, 1e-4], [0.7, 1e-2], [2.25, 1e-4], [2.25, 1e-2]])

    def test_int_steps_for_all_continuous(self, numeric):
        assert numeric.grid(3).shape == (3 * 3 * 3 * 3, 4)

    def test_steps_dict_must_match_continuous_parameters(self, numeric):
        with pytest.raises(ValueError, match="missing \\['Z'\\]"):
            numeric.grid({"mass": 2, "helium": 2})
        with pytest.raises(ValueError, match="opacity"):
            numeric.grid({"mass": 2, "helium": 2, "Z": 2, "opacity": 2})

    def test_max_points(self, numeric):
        with pytest.raises(ValueError, match="max_points"):
            numeric.grid(100, max_points=10_000)


# ----------------------------------------------------------------------
# Saving and loading
# ----------------------------------------------------------------------

class TestSaveLoad:
    def test_round_trip(self, mixed, tmp_path):
        path = mixed.save_parameter_set(tmp_path, name="stars")
        assert path == str(tmp_path / "stars.param_set")
        loaded = ParameterSet.read_parameter_set(path)
        assert loaded == mixed and loaded.names == mixed.names

    def test_explicit_file_and_default_name(self, numeric, tmp_path, monkeypatch):
        assert numeric.save_parameter_set(tmp_path / "x.json") == str(tmp_path / "x.json")
        monkeypatch.chdir(tmp_path)
        assert numeric.save_parameter_set() == "parameter_set.param_set"

    def test_file_is_a_list_in_column_order(self, mixed, tmp_path):
        with open(mixed.save_parameter_set(tmp_path)) as f:
            data = json.load(f)
        assert data["format_version"] == 1
        assert [entry["name"] for entry in data["parameters"]] == list(mixed.names)

    def test_unsupported_format_rejected(self, mixed, tmp_path):
        path = tmp_path / "bad.param_set"
        for data in ({"format_version": 2, "parameters": []}, {"mass": {"name": "mass"}}):
            path.write_text(json.dumps(data))
            with pytest.raises(ValueError, match="Unsupported parameter-set format_version"):
                ParameterSet.read_parameter_set(path)

    def test_non_json_file_rejected(self, tmp_path):
        path = tmp_path / "binary.param_set"
        path.write_bytes(bytes(range(128, 256)))
        with pytest.raises(ValueError, match="not a JSON parameter-set file"):
            ParameterSet.read_parameter_set(path)

    def test_from_parameter_files(self, mass, metallicity, tmp_path):
        paths = [mass.save_parameter(tmp_path), metallicity.save_parameter(tmp_path)]
        assert ParameterSet.from_parameter_files(paths) == ParameterSet([mass, metallicity])


# ----------------------------------------------------------------------
# Subsets by kind
# ----------------------------------------------------------------------

def test_continuous_and_discrete_subsets(mixed):
    assert mixed.continuous().names == ("mass", "Z")
    assert mixed.discrete().names == ("opacity",)
    assert mixed.categorical().names == ("net",)
    assert ParameterSet([mixed["net"]]).continuous().names == ()


# ----------------------------------------------------------------------
# Group prior per each parameter's spacing
# ----------------------------------------------------------------------

class TestGroupPriorSpacing:
    def test_default_priors_give_a_constant(self, mass, metallicity, network):
        ps = ParameterSet([mass, metallicity, Parameter("opac", discrete_steps=[0.01, 0.1, 1.0], log_space=True), network])
        values = ps.sample(500, rng=0)
        lp = ps.log_prior(values)
        np.testing.assert_allclose(lp, lp[0])
        expected = -math.log(2.25 - 0.7) - math.log(math.log(1e2)) - math.log(math.log(1e2)) - math.log(3)
        assert lp[0] == pytest.approx(expected)

    def test_override_all_gives_a_constant(self, numeric):
        lp = numeric.log_prior(numeric.sample(200, rng=1), uniform_override=True)
        np.testing.assert_allclose(lp, lp[0])

    def test_log_spaced_gaussian_includes_ln_x(self, mass):
        z = Parameter("Z", 1e-4, 1e-1, log_space=True, prior="gaussian",
                      prior_kwargs={"central_value": 0.02, "central_err": 0.01})
        z_linear = Parameter("Z", 1e-4, 1e-1, prior="gaussian", prior_kwargs={"central_value": 0.02, "central_err": 0.01})
        values = ParameterSet([mass, z]).sample(50, rng=2)
        np.testing.assert_allclose(
            ParameterSet([mass, z]).log_prior(values),
            ParameterSet([mass, z_linear]).log_prior(values) + np.log(values[:, 1]),
        )


# ----------------------------------------------------------------------
# Encoding for a network with categorical inputs
# ----------------------------------------------------------------------

class TestEncode:
    @pytest.fixture
    def two_categoricals(self, mass, metallicity, opacity, network):
        return ParameterSet([mass, network, metallicity, Parameter("eos", categories=["OPAL", "FreeEOS"]), opacity])

    def test_feature_names_and_count(self, two_categoricals):
        assert two_categoricals.feature_names == (
            "mass", "net=basic", "net=approx21", "net=mesa_49", "Z", "eos=OPAL", "eos=FreeEOS", "opacity")
        assert two_categoricals.num_features == 8

    def test_columns(self, two_categoricals):
        values = np.array([[1.475, "approx21", 1e-3, "FreeEOS", 1.0],
                           [0.7, "basic", 1e-2, "OPAL", 0.01]], dtype=object)
        encoded = two_categoricals.encode(values)
        assert encoded.dtype == float and encoded.shape == (2, 8)
        np.testing.assert_allclose(encoded, [[0.5, 0, 1, 0, 0.5, 0, 1, 1.0],
                                             [0.0, 1, 0, 0, 1.0, 1, 0, 0.0]])

    def test_numeric_columns_match_to_unit(self, two_categoricals):
        values = two_categoricals.sample(40, rng=3)
        encoded = two_categoricals.encode(values)
        unit = two_categoricals.to_unit(values)
        names = two_categoricals.feature_names
        for j, p in enumerate(two_categoricals):
            if not p.is_categorical:
                np.testing.assert_allclose(encoded[:, names.index(p.name)], unit[:, j])

    def test_one_hot_rows_sum_to_one_per_categorical(self, two_categoricals):
        encoded = two_categoricals.encode(two_categoricals.sample(40, rng=4))
        np.testing.assert_array_equal(encoded[:, 1:4].sum(axis=1), 1)
        np.testing.assert_array_equal(encoded[:, 5:7].sum(axis=1), 1)

    def test_single_point_and_numeric_set(self, two_categoricals, numeric):
        point = two_categoricals.center()
        assert two_categoricals.encode(point).shape == (8,)
        np.testing.assert_allclose(numeric.encode(numeric.center()), numeric.to_unit(numeric.center()))

    def test_unknown_label_raises(self, two_categoricals):
        with pytest.raises(ValueError, match="unknown categories"):
            two_categoricals.encode([1.0, "nope", 1e-3, "OPAL", 0.1])


# ----------------------------------------------------------------------
# Rows of one categorical combination
# ----------------------------------------------------------------------

class TestCombinationMask:
    @pytest.fixture
    def ps(self, mass, network):
        return ParameterSet([mass, network, Parameter("eos", categories=["OPAL", "FreeEOS"])])

    @pytest.fixture
    def values(self):
        return np.array([[1.0, "basic", "OPAL"], [1.1, "basic", "FreeEOS"],
                         [1.2, "mesa_49", "OPAL"], [1.3, "basic", "OPAL"]], dtype=object)

    def test_tuple_combination(self, ps, values):
        np.testing.assert_array_equal(ps.combination_mask(values, ("basic", "OPAL")), [True, False, False, True])

    def test_dict_may_name_some_parameters(self, ps, values):
        np.testing.assert_array_equal(ps.combination_mask(values, {"net": "basic"}), [True, True, False, True])
        np.testing.assert_array_equal(ps.combination_mask(values, {"eos": "OPAL", "net": "mesa_49"}),
                                      [False, False, True, False])

    def test_every_combination_partitions_the_rows(self, ps):
        values = ps.sample(300, rng=5)
        masks = np.array([ps.combination_mask(values, c) for c in ps.combinations()])
        np.testing.assert_array_equal(masks.sum(axis=0), 1)

    def test_single_point(self, ps, values):
        assert ps.combination_mask(values[2], ("mesa_49", "OPAL")) is True

    def test_errors(self, ps, values):
        with pytest.raises(ValueError, match="needs 2 labels"):
            ps.combination_mask(values, ("basic",))
        with pytest.raises(ValueError, match="unknown categories"):
            ps.combination_mask(values, ("basic", "nope"))
        with pytest.raises(ValueError, match="not categorical parameters"):
            ps.combination_mask(values, {"mass": 1.0})

    def test_set_without_categoricals(self, numeric):
        values = numeric.sample(5, rng=6)
        np.testing.assert_array_equal(numeric.combination_mask(values, ()), [True] * 5)
