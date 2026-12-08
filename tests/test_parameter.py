"""pytest suite for ale.parameter and ale.priors."""

import copy
import dataclasses
import json
import math
import pickle
import sys
import warnings

import numpy as np
import pytest

import ale.priors as prior_registry
from ale.parameter import Parameter
from ale.priors import available_priors, get_prior, register_prior, unregister_prior
import _test_priors as priors


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def mass():
    return Parameter("Mass", 0.7, 2.25)


@pytest.fixture
def gaussian():
    return Parameter("Y", 0.2, 0.4, prior="Gaussian", prior_kwargs={"central_value": 0.3, "central_err": 0.02})


@pytest.fixture
def metallicity():
    return Parameter("Z", 1e-4, 1e-1, log_space=True)


@pytest.fixture
def nuc():
    return Parameter("nuc", discrete_steps=[0.5, -0.5, 0.0])


@pytest.fixture
def log_steps():
    return Parameter("opacity", discrete_steps=[1e-3, 1e-2, 1e-1, 1.0], log_space=True)


@pytest.fixture
def registered_triangle():
    register_prior("test_triangle", priors.triangle_prior)
    yield "test_triangle"
    unregister_prior("test_triangle")


# ----------------------------------------------------------------------
# Construction and validation
# ----------------------------------------------------------------------

class TestConstruction:
    def test_positional_order(self):
        p = Parameter("Mass", 0.7, 2.25, "continuous", None, None, False, "gaussian",
                      {"central_value": 1, "central_err": 0.1})
        assert (p.name, p.lower, p.upper, p.kind, p.log_space, p.prior) == \
               ("Mass", 0.7, 2.25, "continuous", False, "gaussian")

    def test_blank_parameter_is_allowed(self):
        p = Parameter()
        assert p.name is None and p.kind is None and p.num_values is None

    def test_blank_parameter_log_prior_raises(self):
        with pytest.raises(ValueError, match="no bounds, steps or categories"):
            Parameter().log_prior(1.0)

    def test_kind_inferred(self):
        assert Parameter("a", 0, 1).kind == "continuous"
        assert Parameter("b", discrete_steps=[1, 2]).kind == "discrete"
        assert Parameter("c", categories=["x", "y"]).kind == "categorical"

    def test_kind_properties(self):
        p = Parameter("c", categories=["x", "y"])
        assert p.is_categorical and not p.is_discrete and not p.is_continuous

    def test_kind_case_insensitive_and_validated(self):
        assert Parameter("a", 0, 1, kind="Continuous").kind == "continuous"
        with pytest.raises(ValueError, match="kind must be one of"):
            Parameter("a", 0, 1, kind=True)
        with pytest.raises(ValueError, match="kind must be one of"):
            Parameter("a", 0, 1, kind="ordinal")

    def test_steps_and_categories_together_rejected(self):
        with pytest.raises(ValueError, match="not both"):
            Parameter("a", discrete_steps=[1], categories=["x"])

    def test_weights_on_continuous_rejected(self):
        with pytest.raises(ValueError, match="weights are for discrete"):
            Parameter("a", 0, 1, weights=[1, 2])

    def test_missing_bounds_become_infinite(self):
        p = Parameter("a", 0, None)
        assert p.upper == math.inf and type(p.lower) is float

    def test_lower_not_below_upper_rejected(self):
        with pytest.raises(ValueError, match="must be below"):
            Parameter("a", 5, 1)
        with pytest.raises(ValueError, match="single step"):
            Parameter("a", 1, 1)

    @pytest.mark.parametrize("lower, upper", [(-4, -1), (0, 1)])
    def test_log_space_needs_positive_linear_bounds(self, lower, upper):
        with pytest.raises(ValueError, match="linear units"):
            Parameter("Z", lower, upper, log_space=True)

    def test_unknown_keyword_rejected(self):
        with pytest.raises(TypeError):
            Parameter("a", 0, 1, central_value=3)


# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------

class TestRegistry:
    def test_builtins_registered(self):
        assert {"uniform", "log-uniform", "gaussian", "log-normal", "power-law"} <= set(available_priors())

    def test_lookup_is_case_insensitive(self):
        assert get_prior("Log-Uniform").name == "log-uniform"
        assert Parameter("a", 0, 1, prior="UNIFORM").prior == "uniform"

    def test_unknown_name_lists_registered_priors(self):
        with pytest.raises(KeyError, match="Registered priors"):
            Parameter("a", 0, 1, prior="cauchy")

    def test_register_and_use_by_name(self, registered_triangle):
        p = Parameter("a", 0, 2, prior=registered_triangle)
        assert p.prior_name == "test_triangle"
        assert p.log_prior(0.5) == pytest.approx(math.log(0.5))

    def test_decorator_form(self):
        @register_prior("test_flat_decorated")
        def flat(x):
            return 1.0
        try:
            assert flat(0.3) == 1.0  # decorator returns the function unchanged
            assert Parameter("a", 0, 1, prior="test_flat_decorated").log_prior(0.5) == 0.0
        finally:
            unregister_prior("test_flat_decorated")

    def test_duplicate_name_rejected_unless_overwrite(self, registered_triangle):
        with pytest.raises(ValueError, match="already registered"):
            register_prior("test_triangle", priors.exp_prior)
        register_prior("test_triangle", priors.exp_prior, overwrite=True)
        assert get_prior("test_triangle").func is priors.exp_prior

    def test_aliases(self):
        register_prior("test_aliased", priors.exp_prior, aliases=("test_alias",))
        try:
            assert get_prior("test_alias").name == "test_aliased"
        finally:
            unregister_prior("test_aliased")
        with pytest.raises(KeyError):
            get_prior("test_alias")

    def test_reserved_name(self):
        with pytest.raises(ValueError):
            register_prior("custom", priors.exp_prior)

    def test_registered_function_passed_directly_is_stored_by_name(self, registered_triangle):
        assert Parameter("a", 0, 2, prior=priors.triangle_prior).prior == "test_triangle"

    def test_prior_kwargs_are_passed_and_checked(self):
        @register_prior("test_power")
        def power(x, exponent):
            return x ** exponent
        try:
            p = Parameter("a", 1, 2, prior="test_power", prior_kwargs={"exponent": 2})
            assert p.log_prior(1.5) == pytest.approx(2 * math.log(1.5))
            with pytest.raises(ValueError, match="needs prior_kwargs"):
                Parameter("a", 1, 2, prior="test_power")
            with pytest.raises(ValueError, match="does not accept"):
                Parameter("a", 1, 2, prior="test_power", prior_kwargs={"exponent": 2, "expnt": 3})
        finally:
            unregister_prior("test_power")

    def test_bad_signature_rejected_at_registration(self):
        def positional_only(x, y, /):
            return 1.0
        with pytest.raises(TypeError, match="first argument"):
            register_prior("test_bad", positional_only)

    def test_user_priors_module_loaded_on_demand(self, monkeypatch):
        monkeypatch.setattr(prior_registry, "_USER_PRIORS_MODULE", "_lazy_priors")
        monkeypatch.setattr(prior_registry, "_user_priors_loaded", False)
        sys.modules.pop("_lazy_priors", None)
        try:
            p = Parameter("a", 0, 2, prior="lazy_triangle")
            assert p.log_prior(1.0) == pytest.approx(0.0)
        finally:
            unregister_prior("lazy_triangle")
            sys.modules.pop("_lazy_priors", None)

    def test_missing_user_priors_module_is_fine(self, monkeypatch):
        monkeypatch.setattr(prior_registry, "_USER_PRIORS_MODULE", "no_such_priors_module")
        monkeypatch.setattr(prior_registry, "_user_priors_loaded", False)
        with pytest.raises(KeyError):
            get_prior("still_unknown")


# ----------------------------------------------------------------------
# Built-in priors (normalised)
# ----------------------------------------------------------------------

def _spacing_grid(p, n=200_001):
    """Evenly spaced points in the parameter's spacing coordinate (x, or ln x), with their spacing step."""
    if p.log_space:
        y = np.linspace(math.log(p.lower), math.log(p.upper), n)
        x = np.exp(y)
        x[0], x[-1] = p.lower, p.upper  # exp(log(b)) can land a hair outside the bounds
        return x, y
    x = np.linspace(p.lower, p.upper, n)
    return x, x


def _integral(p, n=200_001):
    """Integral of exp(log_prior) over the parameter's own spacing coordinate (trapezoid rule)."""
    x, y = _spacing_grid(p, n)
    d = np.exp(p.log_prior(x))
    return float(np.sum(0.5 * (d[1:] + d[:-1]) * np.diff(y)))


def _visited(p, n=400_001):
    """
    Probability a walker moving through the parameter's spacing coordinate
    spends near each discrete step: the integral of exp(log_prior) over each
    step's region.
    """
    x, y = _spacing_grid(p, n)
    d = np.exp(p.log_prior(x)) * np.gradient(y)
    snapped = p.snap(x)
    return np.array([d[snapped == step].sum() for step in p.discrete_steps])


class TestUniformPrior:
    def test_normalised(self, mass):
        assert mass.log_prior(1.0) == pytest.approx(-math.log(1.55))
        assert _integral(mass) == pytest.approx(1.0)

    def test_edges_inside_outside(self, mass):
        assert mass.log_prior(0.7) == mass.log_prior(2.25) == mass.log_prior(1.0)
        assert mass.log_prior(3.0) == -np.inf

    def test_scalar_returns_plain_float(self, mass):
        assert type(mass.log_prior(1.0)) is float

    def test_array_keeps_shape(self, mass):
        x = np.array([[0.5, 1.0], [2.0, 3.0]])
        c = -math.log(1.55)
        np.testing.assert_allclose(mass.log_prior(x), [[-np.inf, c], [c, -np.inf]])

    def test_nan_is_out_of_bounds(self, mass):
        assert mass.log_prior(np.nan) == -np.inf
        assert mass.log_prior(float("nan")) == -np.inf

    def test_infinite_bound_is_unnormalised(self):
        p = Parameter("a", 0, None)
        assert p.log_prior(1e9) == 0.0 and p.log_prior(-1.0) == -np.inf

    def test_uniform_override(self, gaussian):
        assert gaussian.log_prior(0.25, uniform_override=True) == pytest.approx(-math.log(0.2))


class TestLogUniformPrior:
    def test_is_default_for_log_space(self, metallicity):
        assert metallicity.prior_name == "log-uniform"
        assert "linear units" in str(metallicity)

    def test_constant_per_ln_x(self, metallicity):
        x = np.geomspace(1e-4, 1e-1, 25)
        np.testing.assert_allclose(metallicity.log_prior(x), -math.log(math.log(1e3)))
        assert _integral(metallicity) == pytest.approx(1.0, rel=1e-6)

    def test_is_scipy_density_plus_ln_x(self, metallicity):
        stats = pytest.importorskip("scipy.stats")
        x = np.geomspace(1e-4, 1e-1, 20)
        np.testing.assert_allclose(metallicity.log_prior(x), stats.loguniform(1e-4, 1e-1).logpdf(x) + np.log(x))

    def test_on_a_linear_parameter_it_is_per_x(self):
        p = Parameter("a", 1, 10, prior="log-uniform")
        x = np.array([1.0, 2.0, 5.0])
        np.testing.assert_allclose(p.log_prior(x), -np.log(x) - math.log(math.log(10)))
        assert _integral(p) == pytest.approx(1.0, rel=1e-4)

    def test_explicit_prior_needs_positive_lower(self):
        with pytest.raises(ValueError, match="linear units"):
            Parameter("a", 0, 10, prior="log-uniform")


class TestGaussianPrior:
    def test_mean_is_the_peak_not_minus_inf(self, gaussian):
        x = np.linspace(0.2, 0.4, 101)
        assert np.argmax(gaussian.log_prior(x)) == 50
        assert np.isfinite(gaussian.log_prior(0.3))

    def test_one_sigma_offset(self, gaussian):
        assert gaussian.log_prior(0.3) - gaussian.log_prior(0.32) == pytest.approx(0.5)

    def test_untruncated_matches_normal(self):
        p = Parameter("a", -np.inf, np.inf, prior="gaussian", prior_kwargs={"central_value": 1.0, "central_err": 2.0})
        expected = -0.5 * 0.25 - math.log(2.0 * math.sqrt(2 * math.pi))
        assert p.log_prior(2.0) == pytest.approx(expected)

    def test_truncated_matches_scipy(self):
        stats = pytest.importorskip("scipy.stats")
        mu, sigma, lo, hi = 0.3, 0.05, 0.28, 0.45  # asymmetric truncation
        p = Parameter("a", lo, hi, prior="gaussian", prior_kwargs={"central_value": mu, "central_err": sigma})
        x = np.linspace(lo, hi, 30)
        ref = stats.truncnorm((lo - mu) / sigma, (hi - mu) / sigma, loc=mu, scale=sigma).logpdf(x)
        np.testing.assert_allclose(p.log_prior(x), ref, rtol=1e-10)

    def test_integrates_to_one(self, gaussian):
        assert _integral(gaussian) == pytest.approx(1.0, rel=1e-6)

    def test_bounds_deep_in_one_tail(self):
        # mass ~1e-23: needs the erfc branch to avoid cancellation
        p = Parameter("a", 10, 11, prior="gaussian", prior_kwargs={"central_value": 0, "central_err": 1})
        assert _integral(p) == pytest.approx(1.0, rel=1e-4)

    def test_truncated_at_bounds(self, gaussian):
        assert gaussian.log_prior(0.41) == -np.inf

    def test_requires_its_kwargs(self):
        with pytest.raises(ValueError, match="central_value"):
            Parameter("a", 0, 1, prior="gaussian")

    def test_sigma_must_be_positive(self):
        with pytest.raises(ValueError, match="positive"):
            Parameter("a", 0, 1, prior="gaussian", prior_kwargs={"central_value": 0.5, "central_err": 0})

    def test_no_mass_between_bounds_rejected(self):
        with pytest.raises(ValueError, match="no mass"):
            Parameter("a", 100, 101, prior="gaussian", prior_kwargs={"central_value": 0, "central_err": 1})


@pytest.mark.parametrize("fixture", ["mass", "gaussian", "metallicity"])
def test_single_value_and_array_paths_agree(fixture, request):
    p = request.getfixturevalue(fixture)
    x = np.concatenate([[p.lower, p.upper, np.nan, -1.0, 1e9], np.linspace(p.lower, p.upper, 50)])
    singles = [p.log_prior(float(v)) for v in x]
    np.testing.assert_allclose(singles, p.log_prior(x), rtol=1e-14)
    assert all(type(s) is float for s in singles)


# ----------------------------------------------------------------------
# Custom callables passed directly as prior
# ----------------------------------------------------------------------

class TestCustomPrior:
    def test_bounds_passed_by_name(self):
        p = Parameter("a", 0, 2, prior=priors.triangle_prior)
        assert p.prior_name == "custom"
        assert p.log_prior(0.5) == pytest.approx(math.log(0.5))

    def test_one_argument_prior(self):
        p = Parameter("a", 0, 5, prior=priors.exp_prior)
        assert p.log_prior(2.0) == pytest.approx(-2.0)

    def test_never_called_outside_bounds(self):
        seen = []
        def recording(x):
            seen.append(x)
            return 1.0
        out = Parameter("a", 0, 1, prior=recording).log_prior(np.array([-1.0, 0.5, 2.0]))
        assert seen == [0.5]
        np.testing.assert_array_equal(out, [-np.inf, 0.0, -np.inf])

    def test_errors_inside_the_prior_are_not_hidden(self):
        def broken(x, lower, upper):
            raise RuntimeError("bug inside user prior")
        with pytest.raises(RuntimeError, match="bug inside user prior"):
            Parameter("a", 0, 1, prior=broken).log_prior(0.5)

    def test_zero_density_gives_minus_inf_without_warning(self):
        p = Parameter("a", 0, 1, prior=lambda x: 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert p.log_prior(0.5) == -np.inf

    @pytest.mark.parametrize("bad", [-1.0, np.nan])
    def test_negative_or_nan_density_rejected(self, bad):
        with pytest.raises(ValueError, match="negative or NaN"):
            Parameter("a", 0, 1, prior=lambda x: bad).log_prior(0.5)

    def test_vectorized_prior_called_once(self):
        calls = []
        def vec(x):
            calls.append(np.shape(x))
            return np.ones_like(x)
        Parameter("a", 0, 1, prior=vec, vectorized_prior=True).log_prior(np.linspace(0, 1, 100))
        assert calls == [(100,)]

    def test_vectorized_prior_wrong_shape_rejected(self):
        p = Parameter("a", 0, 1, prior=lambda x: np.ones(3), vectorized_prior=True)
        with pytest.raises(ValueError, match="shape"):
            p.log_prior(np.array([0.2, 0.4]))

    def test_prior_replaced_with_replace(self):
        p = Parameter("a", 0, 5, prior=priors.exp_prior)
        q = p.replace(prior=priors.triangle_prior)
        assert q.log_prior(2.5) == pytest.approx(0.0)
        assert p.log_prior(1.0) == pytest.approx(-1.0)  # original unchanged

    def test_bad_signature_rejected_early(self):
        def needs_extra(x, scale):
            return 1.0
        with pytest.raises(ValueError, match="needs prior_kwargs"):
            Parameter("a", 0, 1, prior=needs_extra)


# ----------------------------------------------------------------------
# Discrete storage
# ----------------------------------------------------------------------

class TestDiscreteStorage:
    def test_sorted_float_array_with_derived_bounds(self, nuc):
        assert isinstance(nuc.discrete_steps, np.ndarray) and nuc.discrete_steps.dtype == float
        np.testing.assert_array_equal(nuc.discrete_steps, [-0.5, 0.0, 0.5])
        assert (nuc.lower, nuc.upper) == (-0.5, 0.5)

    def test_duplicates_removed_with_warning(self):
        with pytest.warns(UserWarning, match="duplicate"):
            p = Parameter("n", discrete_steps=[1, 2, 2])
        np.testing.assert_array_equal(p.discrete_steps, [1.0, 2.0])

    def test_strings_rejected(self):
        with pytest.raises(TypeError, match="numbers"):
            Parameter("n", discrete_steps=["0.5", "0.0"])

    def test_empty_or_non_finite_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            Parameter("n", discrete_steps=[])
        with pytest.raises(ValueError, match="finite"):
            Parameter("n", discrete_steps=[1.0, np.inf])

    def test_conflicting_bounds_rejected(self):
        with pytest.raises(ValueError, match="does not match"):
            Parameter("n", lower=0, discrete_steps=[1, 2])

    def test_matching_bounds_accepted(self):
        assert Parameter("n", 1, 2, discrete_steps=[2, 1]).lower == 1.0

    def test_kind_continuous_with_steps_rejected(self):
        with pytest.raises(ValueError, match="kind is 'continuous'"):
            Parameter("n", kind="continuous", discrete_steps=[1, 2])

    def test_discrete_without_steps_rejected(self):
        with pytest.raises(ValueError, match="needs discrete_steps"):
            Parameter("n", kind="discrete")

    def test_strings_point_to_categories(self):
        with pytest.raises(TypeError, match="categories="):
            Parameter("n", discrete_steps=["a", "b"])

    def test_log_space_steps_must_be_positive(self):
        with pytest.raises(ValueError, match="positive"):
            Parameter("n", discrete_steps=[-1, 1], log_space=True)

    def test_replace_steps_resets_bounds(self, nuc):
        q = nuc.replace(discrete_steps=[3, 1, 2])
        np.testing.assert_array_equal(q.discrete_steps, [1.0, 2.0, 3.0])
        assert (q.lower, q.upper) == (1.0, 3.0)
        assert (nuc.lower, nuc.upper) == (-0.5, 0.5)

    def test_grid_returns_a_copy(self, nuc):
        grid = nuc.generate_grid()
        grid[0] = 99
        assert nuc.discrete_steps[0] == -0.5

    def test_num_values(self, nuc):
        assert nuc.num_values == 3


# ----------------------------------------------------------------------
# Discrete priors
# ----------------------------------------------------------------------

class TestDiscretePrior:
    # probabilities: the steps' own probabilities
    def test_default_probability_is_region_width(self, nuc):
        # steps -0.5, 0, 0.5: regions [-0.5,-0.25], [-0.25,0.25], [0.25,0.5] of a range of width 1
        np.testing.assert_allclose(nuc.probabilities(), [0.25, 0.5, 0.25])
        assert nuc.prior_name == "uniform" and "width of its region" in str(nuc)

    def test_uneven_steps(self):
        p = Parameter("opacity", discrete_steps=[0.01, 0.1, 1.0])
        # regions [0.01, 0.055], [0.055, 0.55], [0.55, 1.0]
        np.testing.assert_allclose(p.probabilities(), np.array([0.045, 0.495, 0.45]) / 0.99)

    def test_log_space_widths_measured_in_log(self, log_steps):
        # steps evenly spaced in log10 (-3, -2, -1, 0): ends get half a region
        np.testing.assert_allclose(log_steps.probabilities(), [1 / 6, 1 / 3, 1 / 3, 1 / 6])
        assert "log space" in str(log_steps)

    def test_probabilities_sum_to_one_and_are_read_only(self, nuc):
        probs = nuc.probabilities()
        assert probs.sum() == pytest.approx(1.0)
        with pytest.raises(ValueError, match="read-only"):
            probs[0] = 1.0

    def test_probabilities_not_for_continuous(self, mass):
        with pytest.raises(TypeError, match="probabilities"):
            mass.probabilities()

    # log_prior: a density per unit of the parameter's spacing
    @pytest.mark.parametrize("make", [
        lambda: Parameter("n", discrete_steps=[0.01, 0.1, 1.0]),
        lambda: Parameter("n", discrete_steps=[1e-3, 3e-3, 1e-1, 1.0], log_space=True),
        lambda: Parameter("n", discrete_steps=[0.01, 0.1, 1.0], weights=[1, 1, 1]),
        lambda: Parameter("n", discrete_steps=[1e-3, 3e-3, 1e-1, 1.0], log_space=True, weights=[4, 1, 2, 3]),
        lambda: Parameter("n", discrete_steps=[0.1, 0.2, 0.4], prior="gaussian",
                          prior_kwargs={"central_value": 0.2, "central_err": 0.1}),
    ])
    def test_walker_visits_each_step_with_its_probability(self, make):
        p = make()
        np.testing.assert_allclose(_visited(p), p.probabilities(), atol=1e-4)
        assert _integral(p) == pytest.approx(1.0, abs=1e-4)

    def test_default_density_equals_continuous_uniform(self):
        for log_space in (False, True):
            d = Parameter("n", discrete_steps=[1e-3, 3e-3, 1e-1, 1.0], log_space=log_space)
            c = Parameter("c", 1e-3, 1.0, log_space=log_space)
            x = np.geomspace(1e-3, 1.0, 50)
            np.testing.assert_allclose(d.log_prior(x), c.log_prior(x))

    def test_density_is_flat_within_each_region(self):
        p = Parameter("n", discrete_steps=[0.0, 1.0, 3.0], weights=[1, 2, 5])
        # regions [0, 0.5], [0.5, 2], [2, 3]; density = probability / width
        np.testing.assert_allclose(np.exp(p.log_prior([0.1, 0.4, 0.6, 1.9, 2.1, 3.0])),
                                   [(1 / 8) / 0.5] * 2 + [(2 / 8) / 1.5] * 2 + [(5 / 8) / 1.0] * 2)
        assert p.log_prior(0.5) == p.log_prior(0.0)  # a tie goes to the lower step

    def test_log_space_density_flat_in_ln_x(self, log_steps):
        x = np.geomspace(1e-3, 1.0, 200)
        np.testing.assert_allclose(log_steps.log_prior(x), log_steps.log_prior(log_steps.snap(x)))
        # 0.04 is nearer 0.01 linearly but nearer 0.1 in log space
        assert log_steps.log_prior(0.04) == log_steps.log_prior(0.1)

    def test_single_step_has_probability_one(self):
        assert Parameter("n", discrete_steps=[4.0]).log_prior(4.0) == 0.0
        p = Parameter("n", discrete_steps=[7], prior="gaussian", prior_kwargs={"central_value": 0, "central_err": 1})
        assert p.log_prior(7.0) == 0.0 and p.probabilities().tolist() == [1.0]

    def test_outside_bounds_and_nan_are_impossible(self, nuc):
        np.testing.assert_array_equal(nuc.log_prior([-0.6, 9.0, np.nan]), [-np.inf] * 3)
        assert nuc.log_prior(9.0) == -np.inf and nuc.log_prior(float("nan")) == -np.inf

    def test_contains_stays_strict(self, nuc):
        assert np.isfinite(nuc.log_prior(0.25)) and not nuc.contains(0.25)

    def test_float_noise_at_the_end_steps_tolerated(self):
        p = Parameter("n", discrete_steps=[0.1, 0.3])
        assert p.contains(0.1 + 0.2)  # 0.30000000000000004
        assert p.log_prior(0.1 + 0.2) == p.log_prior(0.3)
        assert p.log_prior(np.array([0.1 + 0.2]))[0] == p.log_prior(0.3)
        assert p.log_prior(0.3001) == -np.inf

    def test_scalar_and_shape(self, nuc):
        assert type(nuc.log_prior(0.0)) is float
        assert nuc.log_prior([[0.0, 0.5]]).shape == (1, 2)

    # weights and priors
    def test_weights_sequence_follows_sorting(self):
        # given in the user's order [0.5, -0.5, 0.0]; stored sorted [-0.5, 0.0, 0.5]
        p = Parameter("n", discrete_steps=[0.5, -0.5, 0.0], weights=[2, 1, 1])
        np.testing.assert_allclose(p.weights, [0.25, 0.25, 0.5])
        np.testing.assert_allclose(p.probabilities(), [0.25, 0.25, 0.5])
        assert p.prior_name == "weights"

    def test_weights_dict(self):
        p = Parameter("n", discrete_steps=[1, 2, 3], weights={3: 1, 1: 3, 2: 0})
        np.testing.assert_allclose(p.weights, [0.75, 0.0, 0.25])
        assert p.log_prior(2.0) == -np.inf  # zero weight is allowed and means impossible

    @pytest.mark.parametrize("weights, match", [
        ([1, 2], "3 values"),
        ([1, -1, 1], "non-negative"),
        ([0, 0, 0], "not all zero"),
        ({1: 1, 2: 1}, "missing"),
        ({1: 1, 2: 1, 3: 1, 4: 1}, "extra"),
    ])
    def test_bad_weights_rejected(self, weights, match):
        with pytest.raises(ValueError, match=match):
            Parameter("n", discrete_steps=[1, 2, 3], weights=weights)

    def test_weights_with_duplicate_steps_rejected(self):
        with pytest.raises(ValueError, match="ambiguous"):
            Parameter("n", discrete_steps=[1, 1, 2], weights=[1, 1, 1])

    def test_weights_and_prior_together_rejected(self):
        with pytest.raises(ValueError, match="weights or a prior"):
            Parameter("n", discrete_steps=[1, 2], weights=[1, 1], prior="uniform")

    def test_registered_prior_evaluated_at_steps(self):
        steps = np.array([0.1, 0.2, 0.3, 0.4])
        p = Parameter("n", discrete_steps=steps, prior="gaussian",
                      prior_kwargs={"central_value": 0.25, "central_err": 0.1})
        density = np.exp(-0.5 * ((steps - 0.25) / 0.1) ** 2)
        widths = np.array([0.05, 0.1, 0.1, 0.05])  # regions between midpoints, ends half-width
        mass = density * widths
        np.testing.assert_allclose(p.probabilities(), mass / mass.sum())
        assert "region width" in str(p)

    def test_prior_on_log_steps_weights_by_width_in_x(self):
        # a prior is a density in x, so each step's mass uses its region's width in x
        steps = np.array([1e-3, 1e-2, 1e-1])
        p = Parameter("n", discrete_steps=steps, log_space=True, prior="log-uniform")
        np.testing.assert_allclose(p.probabilities(), Parameter("n", discrete_steps=steps, log_space=True).probabilities())

    def test_flat_prior_on_steps_equals_default(self):
        steps = [0.01, 0.1, 1.0]
        flat = Parameter("n", discrete_steps=steps, prior=lambda x: 1.0)
        default = Parameter("n", discrete_steps=steps)
        np.testing.assert_allclose(flat.probabilities(), default.probabilities())
        np.testing.assert_allclose(flat.log_prior(steps), default.log_prior(steps))

    def test_custom_callable_prior_on_steps(self):
        p = Parameter("n", discrete_steps=[1, 2, 3], prior=lambda x: x)
        mass = np.array([1, 2, 3]) * np.array([0.5, 1.0, 0.5])  # density x region width
        np.testing.assert_allclose(p.probabilities(), mass / mass.sum())

    def test_prior_zero_everywhere_rejected(self):
        with pytest.raises(ValueError, match="zero probability to every step"):
            Parameter("n", discrete_steps=[1, 2], prior=lambda x: 0.0)

    def test_uniform_override(self):
        p = Parameter("n", discrete_steps=[1, 3], weights=[3, 1])
        np.testing.assert_allclose(p.probabilities(uniform_override=True), [0.5, 0.5])
        # uniform over [1, 3] in x: density 1/2 everywhere
        assert p.log_prior(1.0, uniform_override=True) == pytest.approx(math.log(0.5))
        assert p.log_prior(2.5, uniform_override=True) == pytest.approx(math.log(0.5))

    def test_contains(self, nuc):
        np.testing.assert_array_equal(nuc.contains([0.0, 0.25, np.nan]), [True, False, False])
        assert nuc.contains(0.5) is True


# ----------------------------------------------------------------------
# Categorical parameters
# ----------------------------------------------------------------------

@pytest.fixture
def network():
    return Parameter("net", categories=["basic", "approx21", "mesa_49"])


class TestCategorical:
    def test_storage_keeps_order(self, network):
        assert network.categories == ("basic", "approx21", "mesa_49")
        assert (network.lower, network.upper, network.num_values) == (None, None, 3)

    def test_numpy_labels_converted(self):
        p = Parameter("c", categories=np.array([1, 2, 3]))
        assert p.categories == (1, 2, 3) and type(p.categories[0]) is int

    def test_duplicates_removed_with_warning(self):
        with pytest.warns(UserWarning, match="duplicate"):
            assert Parameter("c", categories=["a", "b", "a"]).categories == ("a", "b")

    @pytest.mark.parametrize("kwargs, error, match", [
        ({"categories": []}, ValueError, "empty"),
        ({"categories": ["a", 1]}, TypeError, "same type"),
        ({"categories": [[1], [2]]}, TypeError, "str, bool, int or float"),
        ({"categories": [1.0, float("nan")]}, ValueError, "finite"),
        ({"categories": ["a"], "lower": 0}, ValueError, "no bounds"),
        ({"categories": ["a"], "log_space": True}, ValueError, "log_space"),
        ({"categories": ["a"], "prior": "uniform"}, ValueError, "weights="),
        ({"categories": ["a", "a"], "weights": [1, 1]}, ValueError, "ambiguous"),
        ({"kind": "categorical"}, ValueError, "needs categories"),
    ])
    def test_invalid(self, kwargs, error, match):
        with pytest.raises(error, match=match):
            Parameter("c", **kwargs)

    def test_default_uniform(self, network):
        assert network.log_prior("approx21") == pytest.approx(-math.log(3))
        assert "uniform over categories" in str(network)

    def test_weights(self):
        p = Parameter("c", categories=["a", "b"], weights={"b": 3, "a": 1})
        np.testing.assert_allclose(p.weights, [0.25, 0.75])
        assert p.log_prior("b") == pytest.approx(math.log(0.75))

    def test_unknown_and_wrong_type_labels_impossible(self, network):
        np.testing.assert_array_equal(network.log_prior(["basic", "nope", 1]), [-math.log(3), -np.inf, -np.inf])

    def test_bool_and_int_labels_do_not_mix(self):
        # True == 1 in Python, but a bool label must not match an int category
        p = Parameter("c", categories=[0, 1])
        assert p.log_prior(True) == -np.inf and p.contains(1) is True

    def test_numeric_labels(self):
        p = Parameter("c", categories=[10, 20])
        assert p.contains(np.int64(20)) is True and p.contains(20.0) is True

    def test_array_shapes(self, network):
        assert network.log_prior(np.array([["basic", "mesa_49"]])).shape == (1, 2)
        assert type(network.log_prior("basic")) is float

    def test_contains(self, network):
        np.testing.assert_array_equal(network.contains(["basic", "x"]), [True, False])

    def test_no_snap_or_bounds(self, network):
        with pytest.raises(TypeError, match="snap"):
            network.snap("basic")
        with pytest.raises(TypeError, match="in_bounds"):
            network.in_bounds("basic")

    def test_grid_is_a_copy_of_categories(self, network):
        grid = network.generate_grid()
        grid.append("extra")
        assert network.categories == ("basic", "approx21", "mesa_49")

    def test_unit_mapping(self, network):
        np.testing.assert_allclose(network.to_unit(network.categories), [1 / 6, 1 / 2, 5 / 6])
        assert network.from_unit(0.9) == "mesa_49" and network.from_unit(1.0) == "mesa_49"
        assert tuple(network.from_unit(network.to_unit(network.categories))) == network.categories
        with pytest.raises(ValueError, match="unknown categories"):
            network.to_unit("nope")

    def test_uniform_u_selects_categories_equally(self, network):
        u = np.random.default_rng(0).uniform(size=30_000)
        _, counts = np.unique(network.from_unit(u).astype(str), return_counts=True)
        np.testing.assert_allclose(counts / u.size, 1 / 3, atol=0.01)


class TestFastPathsAgree:
    def test_discrete_single_vs_array(self, nuc, log_steps):
        for p in (nuc, log_steps, Parameter("w", discrete_steps=[1, 2, 4], weights=[1, 0, 3])):
            x = np.concatenate([p.discrete_steps, p.discrete_steps * (1 + 1e-12), [0.25, -9, 99, np.nan]])
            np.testing.assert_array_equal([p.log_prior(float(v)) for v in x], p.log_prior(x))

    @pytest.mark.parametrize("categories, probes", [
        (["basic", "approx21", "mesa_49"], ["mesa_49", "basic", "zzz", ""]),
        ([10, 2.5, -3], [10, 2.5, -3.0, 7, np.nan]),
    ])
    def test_categorical_array_vs_general_path(self, categories, probes):
        p = Parameter("c", categories=categories, weights=list(range(1, len(categories) + 1)))
        vectorised = p.log_prior(np.array(probes))
        general = p.log_prior(np.array(probes, dtype=object))
        singles = [p.log_prior(v) for v in probes]
        np.testing.assert_array_equal(vectorised, general)
        np.testing.assert_array_equal(vectorised, singles)

    def test_mixed_list_does_not_stringify_numbers(self):
        p = Parameter("c", categories=["1", "2"])
        np.testing.assert_array_equal(p.contains(["1", 1]), [True, False])

    def test_from_unit_output_feeds_back_in(self):
        p = Parameter("c", categories=["a", "b", "c"])
        labels = p.from_unit(np.linspace(0, 1, 7))
        assert labels.dtype.kind == "U"
        assert np.all(p.contains(labels))


# ----------------------------------------------------------------------
# Index and one-hot encoding
# ----------------------------------------------------------------------

class TestEncoding:
    def test_index_round_trip(self, network, nuc):
        assert network.to_index("mesa_49") == 2 and network.from_index(2) == "mesa_49"
        np.testing.assert_array_equal(nuc.to_index([-0.5, 0.4]), [0, 2])  # snaps first
        assert nuc.from_index(1) == 0.0 and type(nuc.from_index(1)) is float

    def test_bad_indices(self, network, nuc):
        for bad in (3, -1, 1.5):
            with pytest.raises(ValueError, match="integers in"):
                network.from_index(bad)
        with pytest.raises(ValueError, match="NaN"):
            nuc.to_index(np.nan)

    def test_one_hot(self, network):
        np.testing.assert_array_equal(network.one_hot("approx21"), [0, 1, 0])
        encoded = network.one_hot([["basic"], ["mesa_49"]])
        assert encoded.shape == (2, 1, 3)
        np.testing.assert_array_equal(encoded[:, 0], [[1, 0, 0], [0, 0, 1]])

    def test_from_one_hot_and_probabilities(self, network):
        assert network.from_one_hot([0, 0, 1]) == "mesa_49"
        assert list(network.from_one_hot([[0.2, 0.7, 0.1], [0.5, 0.3, 0.2]])) == ["approx21", "basic"]
        with pytest.raises(ValueError, match="length 3"):
            network.from_one_hot([1, 0])

    def test_one_hot_for_discrete(self, nuc):
        np.testing.assert_array_equal(nuc.one_hot(0.5), [0, 0, 1])

    def test_not_for_continuous(self, mass):
        with pytest.raises(TypeError, match="continuous"):
            mass.to_index(1.0)


# ----------------------------------------------------------------------
# snap
# ----------------------------------------------------------------------

class TestSnap:
    def test_scalar_and_array(self, nuc):
        assert nuc.snap(0.3) == 0.5 and type(nuc.snap(0.3)) is float
        np.testing.assert_array_equal(nuc.snap([[-9, -0.2], [0.1, 9]]), [[-0.5, 0.0], [0.0, 0.5]])

    def test_ties_go_to_lower_step(self, nuc):
        assert nuc.snap(0.25) == 0.0

    def test_steps_snap_to_themselves(self, nuc):
        np.testing.assert_array_equal(nuc.snap(nuc.discrete_steps), nuc.discrete_steps)

    def test_log_space_distance(self, log_steps):
        # 0.04 is nearer 0.01 linearly (0.03 vs 0.06) but nearer 0.1 in log space (ratio 2.5 vs 4)
        assert log_steps.snap(0.04) == 0.1
        assert log_steps.snap(-1.0) == 1e-3 and log_steps.snap(0.0) == 1e-3

    def test_single_step(self):
        assert Parameter("n", discrete_steps=[7]).snap([-1, 100]).tolist() == [7.0, 7.0]

    def test_nan_stays_nan(self, nuc):
        assert math.isnan(nuc.snap(np.nan))

    def test_continuous_clips(self, mass):
        np.testing.assert_array_equal(mass.snap([0.0, 1.0, 5.0]), [0.7, 1.0, 2.25])

    def test_matches_brute_force(self, log_steps, nuc):
        rng = np.random.default_rng(1)
        for p, xs in ((nuc, rng.uniform(-1, 1, 500)), (log_steps, 10 ** rng.uniform(-4, 1, 500))):
            space = np.log if p.log_space else (lambda v: v)
            brute = p.discrete_steps[np.argmin(np.abs(space(xs)[:, None] - space(p.discrete_steps)[None, :]), axis=1)]
            np.testing.assert_array_equal(p.snap(xs), brute)


# ----------------------------------------------------------------------
# Unit mapping
# ----------------------------------------------------------------------

class TestUnitMapping:
    def test_continuous_linear(self, mass):
        assert mass.to_unit(0.7) == 0.0 and mass.to_unit(2.25) == 1.0
        assert mass.from_unit(0.0) == 0.7 and mass.from_unit(1.0) == 2.25
        x = np.linspace(0.7, 2.25, 11)
        np.testing.assert_allclose(mass.from_unit(mass.to_unit(x)), x)

    def test_continuous_log(self, metallicity):
        np.testing.assert_allclose(metallicity.to_unit([1e-4, 1e-3, 1e-1]), [0, 1 / 3, 1])
        assert metallicity.from_unit(1.0) == 1e-1 and metallicity.from_unit(0.0) == 1e-4
        np.testing.assert_allclose(metallicity.from_unit(0.5), math.sqrt(1e-4 * 1e-1))

    def test_continuous_outside_bounds_maps_outside_unit(self, mass):
        assert mass.to_unit(3.0) > 1

    def test_from_unit_rejects_out_of_range(self, mass, nuc):
        for p in (mass, nuc):
            for bad in (-0.1, 1.1, np.nan):
                with pytest.raises(ValueError, match=r"\[0, 1\]"):
                    p.from_unit(bad)

    def test_infinite_bounds_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            Parameter("a", 0, np.inf).to_unit(1.0)

    def test_discrete_keeps_real_spacing(self):
        p = Parameter("opacity", discrete_steps=[0.01, 0.1, 1.0])
        np.testing.assert_allclose(p.to_unit(p.discrete_steps), [0.0, 0.09 / 0.99, 1.0])
        q = p.replace(log_space=True)
        np.testing.assert_allclose(q.to_unit(q.discrete_steps), [0.0, 0.5, 1.0])

    def test_discrete_from_unit_interpolates_then_snaps(self, nuc):
        # u maps linearly onto [-0.5, 0.5], then snaps; ties go to the lower step
        np.testing.assert_array_equal(nuc.from_unit([0.0, 0.24, 0.25, 0.26, 0.75, 0.76, 1.0]),
                                      [-0.5, -0.5, -0.5, 0.0, 0.0, 0.5, 0.5])

    def test_single_step_unit_mapping(self):
        p = Parameter("n", discrete_steps=[4.0])
        assert p.to_unit(4.0) == 0.5 and p.from_unit(0.0) == 4.0 and p.from_unit(1.0) == 4.0

    def test_discrete_round_trip(self, log_steps):
        np.testing.assert_array_equal(log_steps.from_unit(log_steps.to_unit(log_steps.discrete_steps)),
                                      log_steps.discrete_steps)

    def test_discrete_uniform_u_selects_steps_with_prior_probability(self, log_steps):
        u = np.random.default_rng(0).uniform(size=60_000)
        _, counts = np.unique(log_steps.from_unit(u), return_counts=True)
        np.testing.assert_allclose(counts / u.size, log_steps.probabilities(), atol=0.01)

    def test_discrete_to_unit_snaps_first(self, nuc):
        assert nuc.to_unit(0.4) == nuc.to_unit(0.5)


# ----------------------------------------------------------------------
# Grids, equality, display
# ----------------------------------------------------------------------

class TestGridEqualityDisplay:
    def test_linear_grid(self, mass):
        np.testing.assert_allclose(mass.generate_grid(10), np.linspace(0.7, 2.25, 10))

    def test_log_grid_exact_endpoints(self, metallicity):
        grid = metallicity.generate_grid(4)
        np.testing.assert_allclose(grid, [1e-4, 1e-3, 1e-2, 1e-1])
        assert grid[0] == 1e-4 and grid[-1] == 1e-1

    def test_grid_needs_finite_bounds(self):
        with pytest.raises(ValueError, match="finite"):
            Parameter("a", 0, np.inf).generate_grid()

    def test_equality(self, mass):
        assert mass == Parameter("Mass", 0.7, 2.25)
        assert mass != Parameter("Mass", 0.7, 2.5)

    def test_str(self, gaussian, nuc, network):
        assert "central_value=0.3" in str(gaussian) and "truncated" in str(gaussian)
        assert "Steps: [-0.5, 0.0, 0.5]" in str(nuc) and "Kind: discrete" in str(nuc)
        assert "Categories: ['basic', 'approx21', 'mesa_49']" in str(network) and "Lower" not in str(network)
        assert "Weights: [0.25, 0.75]" in str(Parameter("c", categories=["a", "b"], weights=[1, 3]))

    def test_weights_compare_after_normalising(self):
        assert Parameter("c", categories=["a", "b"], weights=[1, 3]) == \
               Parameter("c", categories=["a", "b"], weights=[0.25, 0.75])


# ----------------------------------------------------------------------
# Save / load and file_path
# ----------------------------------------------------------------------

class TestSaveLoad:
    @pytest.mark.parametrize("fixture", ["mass", "gaussian", "metallicity", "nuc", "log_steps"])
    def test_round_trip(self, fixture, request, tmp_path):
        p = request.getfixturevalue(fixture)
        path = p.save_parameter(tmp_path)
        assert path == str(tmp_path / f"{p.name}.param")
        assert Parameter.read_parameter(path) == p

    @pytest.mark.parametrize("make", [
        lambda: Parameter("w", discrete_steps=[3, 1, 2], weights=[1, 2, 3]),
        lambda: Parameter("g", discrete_steps=[0.1, 0.2, 0.3], prior="gaussian",
                          prior_kwargs={"central_value": 0.2, "central_err": 0.05}),
        lambda: Parameter("net", categories=["basic", "approx21"]),
        lambda: Parameter("flag", categories=[True, False], weights={True: 1, False: 4}),
        lambda: Parameter("level", categories=[1, 2, 3]),
    ])
    def test_round_trip_discrete_and_categorical(self, make, tmp_path):
        p = make()
        q = Parameter.read_parameter(p.save_parameter(tmp_path))
        assert q == p
        values = p.generate_grid()
        np.testing.assert_array_equal(q.log_prior(values), p.log_prior(values))
        if p.is_categorical:
            assert [type(v) for v in q.categories] == [type(v) for v in p.categories]

    def test_save_to_explicit_file(self, mass, tmp_path):
        path = mass.save_parameter(tmp_path / "m.param")
        assert path == str(tmp_path / "m.param")
        assert Parameter.read_parameter(path) == mass

    def test_no_file_path_attribute(self, mass, tmp_path):
        loaded = Parameter.read_parameter(mass.save_parameter(tmp_path))
        assert not hasattr(loaded, "file_path")

    def test_save_defaults_to_name_in_cwd(self, mass, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert mass.save_parameter() == "Mass.param" and (tmp_path / "Mass.param").exists()

    def test_file_contents(self, mass, tmp_path):
        with open(mass.save_parameter(tmp_path)) as f:
            data = json.load(f)
        assert "file_path" not in data and data["format_version"] == 1 and data["kind"] == "continuous"

    def test_infinite_bounds_round_trip(self, tmp_path):
        p = Parameter("a", -np.inf, np.inf)
        assert Parameter.read_parameter(p.save_parameter(tmp_path)) == p

    def test_registered_prior_restored_by_name(self, registered_triangle, tmp_path):
        p = Parameter("a", 0, 2, prior=registered_triangle)
        with open(p.save_parameter(tmp_path)) as f:
            assert json.load(f)["prior"] == "test_triangle"
        assert Parameter.read_parameter(tmp_path / "a.param") == p

    def test_unregistered_prior_on_load(self, tmp_path):
        register_prior("test_temporary", priors.exp_prior)
        path = Parameter("a", 0, 1, prior="test_temporary").save_parameter(tmp_path)
        unregister_prior("test_temporary")
        with pytest.raises(ValueError, match="not registered"):
            Parameter.read_parameter(path)
        with pytest.warns(UserWarning, match="default prior"):
            assert Parameter.read_parameter(path, strict=False).prior is None

    def test_importable_custom_prior_restored(self, tmp_path):
        p = Parameter("a", 0, 2, prior=priors.triangle_prior)
        q = Parameter.read_parameter(p.save_parameter(tmp_path))
        assert q.prior is priors.triangle_prior

    def test_lambda_prior_warns_then_fails_to_load(self, tmp_path):
        p = Parameter("a", 0, 1, prior=lambda x: 1.0)
        with pytest.warns(UserWarning, match="cannot be restored"):
            path = p.save_parameter(tmp_path)
        with pytest.raises(ValueError, match="could not import"):
            Parameter.read_parameter(path)

    @pytest.mark.parametrize("version", [None, 0, 2, "1"])
    def test_unsupported_format_version_rejected(self, mass, tmp_path, version):
        path = mass.save_parameter(tmp_path)
        with open(path) as f:
            data = json.load(f)
        if version is None:
            del data["format_version"]
        else:
            data["format_version"] = version
        with open(path, "w") as f:
            json.dump(data, f)
        with pytest.raises(ValueError, match="Unsupported parameter format_version"):
            Parameter.read_parameter(path)

    def test_unnamed_parameter_cannot_be_saved(self, tmp_path):
        with pytest.raises(ValueError, match="without a name"):
            Parameter(lower=0, upper=1).save_parameter(tmp_path)

    def test_non_json_file_rejected(self, tmp_path):
        path = tmp_path / "binary.param"
        path.write_bytes(bytes(range(128, 256)))
        with pytest.raises(ValueError, match="not a JSON parameter file"):
            Parameter.read_parameter(path)


# ----------------------------------------------------------------------
# Immutability, replace, copying
# ----------------------------------------------------------------------

class TestImmutability:
    def test_fields_cannot_be_assigned(self, mass):
        with pytest.raises(dataclasses.FrozenInstanceError):
            mass.upper = 3.0
        with pytest.raises(dataclasses.FrozenInstanceError):
            mass.name = "M"

    def test_arrays_are_read_only(self):
        p = Parameter("n", discrete_steps=[1, 2, 3], weights=[1, 1, 2])
        for array in (p.discrete_steps, p.weights):
            with pytest.raises(ValueError, match="read-only"):
                array[0] = 99.0

    def test_prior_kwargs_read_only(self, gaussian):
        with pytest.raises(TypeError, match="cannot be changed"):
            gaussian.prior_kwargs["central_err"] = 1.0
        with pytest.raises(TypeError):
            gaussian.prior_kwargs.update(central_err=1.0)
        assert gaussian.prior_kwargs == {"central_value": 0.3, "central_err": 0.02}

    def test_callers_arrays_are_not_locked(self):
        steps, weights = np.array([1.0, 2.0]), np.array([0.5, 0.5])
        Parameter("n", discrete_steps=steps, weights=weights)
        steps[0] = 0.0
        weights[0] = 0.9  # still writable: the Parameter made its own copies

    def test_categories_are_a_tuple(self, network):
        assert isinstance(network.categories, tuple)

    def test_grid_copy_is_writable(self, nuc):
        grid = nuc.generate_grid()
        grid[0] = 5.0
        assert nuc.discrete_steps[0] == -0.5


class TestReplace:
    def test_changes_one_field_and_leaves_original(self, mass):
        wider = mass.replace(upper=3.0)
        assert (wider.upper, mass.upper) == (3.0, 2.25)
        assert wider.name == "Mass"

    def test_result_is_validated(self, mass):
        with pytest.raises(ValueError, match="must be below"):
            mass.replace(upper=0.1)

    def test_new_steps_reset_bounds(self, nuc):
        assert nuc.replace(discrete_steps=[1, 5]).upper == 5.0

    def test_weights_must_be_restated_when_values_change(self):
        p = Parameter("n", discrete_steps=[1, 2], weights=[1, 3])
        with pytest.raises(ValueError, match="no longer line up"):
            p.replace(discrete_steps=[1, 2, 3])
        assert p.replace(discrete_steps=[1, 2, 3], weights=None).prior_name == "uniform"
        assert p.replace(discrete_steps=[1, 2, 3], weights=[1, 1, 2]).weights[-1] == 0.5

    def test_new_prior_drops_old_kwargs(self, gaussian):
        assert gaussian.replace(prior="uniform").prior_kwargs == {}
        with pytest.raises(ValueError, match="needs prior_kwargs"):
            Parameter("a", 0, 1).replace(prior="gaussian")

    def test_dataclasses_replace_also_works_for_simple_changes(self, mass):
        assert dataclasses.replace(mass, upper=3.0).upper == 3.0


@pytest.mark.parametrize("make", [
    lambda: Parameter("Mass", 0.7, 2.25),
    lambda: Parameter("Y", 0.2, 0.4, prior="gaussian", prior_kwargs={"central_value": 0.3, "central_err": 0.02}),
    lambda: Parameter("n", discrete_steps=[3, 1, 2], weights=[1, 2, 3]),
    lambda: Parameter("net", categories=["basic", "approx21"], weights=[1, 3]),
    lambda: Parameter("a", 0, 2, prior=priors.triangle_prior),
])
def test_copy_deepcopy_and_pickle(make):
    p = make()
    for q in (copy.copy(p), copy.deepcopy(p), pickle.loads(pickle.dumps(p))):
        assert q == p
        if q.discrete_steps is not None:
            assert not q.discrete_steps.flags.writeable
        if q.weights is not None:
            assert not q.weights.flags.writeable
        values = q.generate_grid(5)
        np.testing.assert_array_equal(q.log_prior(values), p.log_prior(values))


def test_hashable_and_consistent_with_equality(mass):
    assert hash(mass) == hash(Parameter("Mass", 0.7, 2.25))
    lookup = {mass: "found"}
    assert lookup[Parameter("Mass", 0.7, 2.25)] == "found"


# ----------------------------------------------------------------------
# uniform_override follows the parameter's spacing
# ----------------------------------------------------------------------

class TestUniformOverrideSpacing:
    def test_log_space_override_is_log_uniform(self):
        p = Parameter("Z", 1e-4, 1e-1, log_space=True, prior="gaussian",
                      prior_kwargs={"central_value": 0.02, "central_err": 0.005})
        x = np.geomspace(1e-4, 1e-1, 7)
        # log-uniform, reported per ln x: a constant
        np.testing.assert_allclose(p.log_prior(x, uniform_override=True), -math.log(math.log(1e3)))
        np.testing.assert_allclose(p.log_prior(x, uniform_override=True),
                                   Parameter("Z", 1e-4, 1e-1, log_space=True).log_prior(x))
        # single-value path agrees
        assert p.log_prior(float(x[1]), uniform_override=True) == pytest.approx(-math.log(math.log(1e3)))

    def test_linear_override_is_flat(self, gaussian):
        values = gaussian.log_prior(np.linspace(0.2, 0.4, 5), uniform_override=True)
        np.testing.assert_allclose(values, -math.log(0.2))

    def test_override_keeps_allowed_range(self, metallicity):
        assert metallicity.log_prior(0.5, uniform_override=True) == -np.inf

    def test_discrete_override_uses_region_widths(self, log_steps):
        weighted = log_steps.replace(weights=[5, 1, 1, 1])
        np.testing.assert_allclose(weighted.probabilities(uniform_override=True), [1 / 6, 1 / 3, 1 / 3, 1 / 6])
        # and the density is the continuous log-uniform one: constant per ln x
        np.testing.assert_allclose(weighted.log_prior(weighted.discrete_steps, uniform_override=True),
                                   -math.log(math.log(1e3)))

    def test_gaussian_on_log_parameter_includes_ln_x(self):
        p = Parameter("Z", 1e-4, 1e-1, log_space=True, prior="gaussian",
                      prior_kwargs={"central_value": 0.02, "central_err": 0.01})
        linear = Parameter("Z", 1e-4, 1e-1, prior="gaussian", prior_kwargs={"central_value": 0.02, "central_err": 0.01})
        x = np.geomspace(1e-4, 1e-1, 30)
        np.testing.assert_allclose(p.log_prior(x), linear.log_prior(x) + np.log(x))
        # a walker in ln x then reproduces the truncated normal's mean
        stats = pytest.importorskip("scipy.stats")
        xs, ys = _spacing_grid(p, 2_000_001)
        w = np.exp(p.log_prior(xs))
        mean = np.trapezoid(w * xs, ys) / np.trapezoid(w, ys)
        expected = stats.truncnorm((1e-4 - 0.02) / 0.01, (1e-1 - 0.02) / 0.01, loc=0.02, scale=0.01).mean()
        assert mean == pytest.approx(expected, rel=1e-5)


# ----------------------------------------------------------------------
# Whole-column evaluation of the built-in priors
# ----------------------------------------------------------------------

class TestTrustedBuiltins:
    def test_only_the_builtins_are_trusted(self, registered_triangle):
        assert all(get_prior(name).trusted for name in ("uniform", "log-uniform", "gaussian", "log-normal", "power-law"))
        assert not get_prior(registered_triangle).trusted
        assert not Parameter("a", 0, 1, prior=lambda x: 1.0)._prior_spec().trusted

    def test_overriding_a_builtin_name_is_not_trusted(self):
        original = get_prior("gaussian")
        try:
            register_prior("gaussian", lambda x, central_value, central_err: 1.0, overwrite=True)
            assert not get_prior("gaussian").trusted
        finally:
            prior_registry._PRIORS["gaussian"] = original

    def test_no_warnings_for_out_of_range_values(self, metallicity, gaussian):
        x = np.array([-1.0, 0.0, 1e-5, 1e-3, 5.0, np.inf, -np.inf, np.nan])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = metallicity.log_prior(x)
            gaussian.log_prior(x)
        assert np.isfinite(out[3]) and np.all(out[[0, 1, 2, 4, 5, 6, 7]] == -np.inf)

    @pytest.mark.parametrize("fixture", ["mass", "gaussian", "metallicity"])
    def test_whole_column_matches_the_checked_path(self, fixture, request):
        # same numbers as evaluating only the in-bounds values through PriorSpec.log_density
        p = request.getfixturevalue(fixture)
        x = np.concatenate([np.linspace(p.lower, p.upper, 40), [p.lower * 0.5, p.upper * 2]])
        spec = p._prior_spec()
        inside = (x >= p.lower) & (x <= p.upper)
        expected = np.full(x.shape, -np.inf)
        checked = spec.log_density(x[inside], spec.call_kwargs(p.lower, p.upper, p.prior_kwargs), "test")
        expected[inside] = checked + (np.log(x[inside]) if p.log_space else 0.0)
        np.testing.assert_allclose(p.log_prior(x), expected, rtol=1e-14)

    def test_cached_call_kwargs_cannot_be_damaged_by_a_prior(self):
        def greedy(x, lower, upper, **kwargs):
            kwargs.clear()  # mutates only its own copy
            return 1.0
        p = Parameter("a", 0, 2, prior=greedy, prior_kwargs={"extra": 1})
        p.log_prior(np.array([0.5, 1.0]))
        assert p._call_kwargs == {"extra": 1, "lower": 0.0, "upper": 2.0}
        assert p.log_prior(1.0) == pytest.approx(0.0)



# ----------------------------------------------------------------------
# Log-normal and power-law priors
# ----------------------------------------------------------------------

def _x_integral(p, n=400_001):
    """Integral of the prior's density in x (log_prior minus the ln x term for log-spaced parameters)."""
    x, y = _spacing_grid(p, n)
    d = np.exp(p.log_prior(x))  # per unit of the spacing coordinate y
    return float(np.sum(0.5 * (d[1:] + d[:-1]) * np.diff(y)))


class TestLogNormalPrior:
    @pytest.fixture
    def z(self):
        # log10(Z) = -2.0 +- 0.3 dex, Z between 1e-4 and 1e-1
        return Parameter("Z", 1e-4, 1e-1, log_space=True, prior="log-normal",
                         prior_kwargs={"central_value": -2.0, "central_err": 0.3})

    def test_matches_scipy_truncated_normal_in_log10(self, z):
        stats = pytest.importorskip("scipy.stats")
        x = np.geomspace(1e-4, 1e-1, 40)
        ref = stats.truncnorm((-4 + 2) / 0.3, (-1 + 2) / 0.3, loc=-2.0, scale=0.3)
        # density in x = density in log10(x) / (x ln 10); log_prior adds ln x for a log-spaced parameter
        np.testing.assert_allclose(z.log_prior(x), ref.logpdf(np.log10(x)) - math.log(math.log(10)), rtol=1e-10)

    def test_normalised(self, z):
        assert _x_integral(z) == pytest.approx(1.0, rel=1e-6)
        linear = z.replace(log_space=False)
        assert _integral(linear, 4_000_001) == pytest.approx(1.0, rel=1e-3)

    def test_peaks_at_central_value_in_log(self, z):
        x = np.geomspace(1e-4, 1e-1, 301)
        assert np.log10(x[np.argmax(z.log_prior(x))]) == pytest.approx(-2.0, abs=0.01)

    def test_single_value_and_array_agree(self, z):
        x = np.concatenate([np.geomspace(1e-4, 1e-1, 20), [5e-5, 0.2, 0.0, -1.0, np.nan]])
        np.testing.assert_allclose([z.log_prior(float(v)) for v in x], z.log_prior(x), rtol=1e-14)

    def test_untruncated_upper_bound(self):
        p = Parameter("a", 1e-3, None, prior="log-normal", prior_kwargs={"central_value": 0.0, "central_err": 0.5})
        assert np.isfinite(p.log_prior(1e6))

    @pytest.mark.parametrize("kwargs, bounds, match", [
        ({"central_value": -2, "central_err": 0.1}, (0.0, 1.0), "positive lower bound"),
        ({"central_value": -2, "central_err": 0.0}, (1e-4, 1.0), "positive number of dex"),
        ({"central_value": 50, "central_err": 0.1}, (1e-4, 1.0), "no mass"),
        ({"central_value": -2}, (1e-4, 1.0), "needs prior_kwargs"),
    ])
    def test_invalid(self, kwargs, bounds, match):
        with pytest.raises(ValueError, match=match):
            Parameter("a", *bounds, prior="log-normal", prior_kwargs=kwargs)


class TestPowerLawPrior:
    @pytest.mark.parametrize("exponent, bounds", [
        (-2.35, (0.1, 100.0)),   # Salpeter IMF
        (-2.35, (0.5, None)),    # normalisable to infinity
        (-1.0, (0.1, 100.0)),
        (0.0, (0.0, 3.0)),
        (1.5, (0.0, 2.0)),
        (-0.5, (0.01, 4.0)),
    ])
    def test_normalised(self, exponent, bounds):
        lower, upper = bounds
        p = Parameter("m", lower, upper, prior="power-law", prior_kwargs={"exponent": exponent})
        if upper is None:
            # integrate analytically to infinity: compare with the formula at a few points
            x = np.array([0.5, 1.0, 10.0])
            beta = exponent + 1
            np.testing.assert_allclose(np.exp(p.log_prior(x)), x ** exponent / (-(0.5 ** beta) / beta))
        else:
            log_p = p.replace(log_space=lower > 0)
            assert _x_integral(log_p, 2_000_001) == pytest.approx(1.0, rel=1e-4)

    def test_special_cases_match_uniform_and_log_uniform(self):
        x = np.linspace(0.2, 9.0, 30)
        flat = Parameter("m", 0.1, 10.0, prior="power-law", prior_kwargs={"exponent": 0})
        log_flat = Parameter("m", 0.1, 10.0, prior="power-law", prior_kwargs={"exponent": -1})
        np.testing.assert_allclose(flat.log_prior(x), Parameter("m", 0.1, 10.0).log_prior(x))
        np.testing.assert_allclose(log_flat.log_prior(x), Parameter("m", 0.1, 10.0, prior="log-uniform").log_prior(x))

    def test_salpeter_slope(self):
        p = Parameter("m", 0.1, 100.0, log_space=True, prior="power-law", prior_kwargs={"exponent": -2.35})
        # per ln m the density goes as m**(-1.35)
        assert p.log_prior(2.0) - p.log_prior(1.0) == pytest.approx(-1.35 * math.log(2.0))

    def test_zero_lower_bound(self):
        p = Parameter("a", 0.0, 2.0, prior="power-law", prior_kwargs={"exponent": 1.5})
        assert p.log_prior(0.0) == -np.inf and p.log_prior(np.array([0.0]))[0] == -np.inf
        flat = Parameter("a", 0.0, 2.0, prior="power-law", prior_kwargs={"exponent": 0})
        assert flat.log_prior(0.0) == pytest.approx(-math.log(2.0))
        assert flat.log_prior(np.array([0.0]))[0] == pytest.approx(-math.log(2.0))

    def test_single_value_and_array_agree(self):
        p = Parameter("m", 0.1, 100.0, log_space=True, prior="power-law", prior_kwargs={"exponent": -2.35})
        x = np.concatenate([np.geomspace(0.1, 100.0, 20), [0.05, 200.0, np.nan]])
        np.testing.assert_allclose([p.log_prior(float(v)) for v in x], p.log_prior(x), rtol=1e-14)

    def test_on_discrete_steps(self):
        steps = [0.1, 1.0, 10.0]
        p = Parameter("m", discrete_steps=steps, log_space=True, prior="power-law", prior_kwargs={"exponent": -1})
        np.testing.assert_allclose(p.probabilities(), Parameter("m", discrete_steps=steps, log_space=True).probabilities())

    @pytest.mark.parametrize("exponent, bounds, match", [
        (-2.0, (0.0, 10.0), "positive lower bound"),
        (-1.0, (0.0, 10.0), "positive lower bound"),
        (0.5, (1.0, None), "cannot be normalised"),
        (-1.0, (1.0, None), "cannot be normalised"),
        (1.0, (-1.0, 1.0), "lower >= 0"),
        (float("inf"), (1.0, 2.0), "finite"),
    ])
    def test_invalid(self, exponent, bounds, match):
        with pytest.raises(ValueError, match=match):
            Parameter("m", *bounds, prior="power-law", prior_kwargs={"exponent": exponent})

    def test_needs_exponent(self):
        with pytest.raises(ValueError, match="needs prior_kwargs \\['exponent'\\]"):
            Parameter("m", 0.1, 1.0, prior="power-law")
