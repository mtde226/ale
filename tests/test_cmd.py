"""pytest suite for ale.cmd: populations, Voronoi cells and the CMD likelihoods (toy isochrone emulator)."""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from ale import Emulator, ModelSpec, Output, OutputSet, Parameter, ParameterSet
from ale.cmd import CMDLikelihood, Gaussian, Population, PowerLaw, Uniform, VoronoiCells

pytestmark = pytest.mark.filterwarnings("ignore::ale.algorithms.EmulatorWarning")

INPUTS = ParameterSet([Parameter("mass", 0.5, 3.0, log_space=True), Parameter("age", 0.1, 1.0)])
OUTPUTS = OutputSet([Output("colour"), Output("mag")])
RF = ModelSpec("random_forest", n_members=1, options={"n_estimators": 20})


def truth(mass, age):
    return 0.5 * (1 - np.log10(mass)) + 0.1 * age, 5 - 4 * np.log10(mass) + 0.3 * age


@pytest.fixture(scope="module")
def emulator():
    rng = np.random.default_rng(0)
    m = np.exp(rng.uniform(np.log(0.5), np.log(3.0), 1500))
    a = rng.uniform(0.1, 1.0, 1500)
    c, g = truth(m, a)
    em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=RF, classifier=None, component_options={"min_runs": 5},
                  random_state=0)
    em.add_data(pd.DataFrame({"mass": m, "age": a, "colour": c, "mag": g, "run": [f"r{i}" for i in range(1500)]}))
    em.train()
    return em


def population():
    return Population(INPUTS, {"mass": PowerLaw("alpha", 0.5, 3.0), "age": Gaussian("mu_age", 0.15, 0.1, 1.0)})


def observed(alpha=2.35, n=3000, seed=1):
    theta = population().sample({"alpha": alpha, "mu_age": 0.5}, n, rng=seed)
    c, g = truth(theta[:, 0], theta[:, 1])
    return np.column_stack([c, g])


def mags(outputs):
    return np.column_stack([outputs["colour"], outputs["mag"]])


def cells_for(obs):
    rng = np.random.default_rng(2)
    return VoronoiCells(obs[rng.choice(len(obs), 60, replace=False)], (obs[:, 0].min() - 0.1, obs[:, 0].max() + 0.1,
                                                                          obs[:, 1].min() - 0.3, obs[:, 1].max() + 0.3),
                        n_area=200_000)


def test_power_law_and_gaussian_draws():
    pop = population()
    x = pop.sample({"alpha": 2.35, "mu_age": 0.5}, 200_000, rng=0)
    a = 2.35
    expected = ((1 - a) / (2 - a)) * (3.0 ** (2 - a) - 0.5 ** (2 - a)) / (3.0 ** (1 - a) - 0.5 ** (1 - a))
    assert x[:, 0].mean() == pytest.approx(expected, rel=0.01)
    lp = PowerLaw(2.35, 0.5, 3.0).log_density(np.linspace(0.5, 3.0, 20001), {})
    assert np.trapezoid(np.exp(lp), np.linspace(0.5, 3.0, 20001)) == pytest.approx(1.0, rel=1e-4)
    assert Uniform(0, 2).log_density(np.array([1.0, 3.0]), {})[1] == -np.inf


def test_cells_areas_and_counts():
    cells = VoronoiCells(np.array([[0.25, 0.5], [0.75, 0.5]]), (0, 1, 0, 1), n_area=200_000)
    assert cells.areas == pytest.approx([0.5, 0.5], abs=0.01)
    assert list(cells.counts(np.array([[0.1, 0.1], [0.9, 0.9], [2.0, 0.0]]))) == [1, 1]


def test_emulator_error_is_required(emulator):
    obs = observed()
    with pytest.raises(ValueError):
        CMDLikelihood(cells_for(obs), obs, emulator, population(), mags, emulator_error="maybe")


@pytest.mark.parametrize("kind", ["multinomial", "poisson"])
def test_likelihood_peaks_near_truth(emulator, kind):
    obs = observed()
    lik = CMDLikelihood(cells_for(obs), obs, emulator, population(), mags, emulator_error="none", kind=kind,
                        n_stars=40_000, contamination=0.001, total=len(obs))
    alphas = [1.5, 2.35, 3.2]
    ll = [lik.log_likelihood({"alpha": a, "mu_age": 0.5}) for a in alphas]
    assert ll[1] > ll[0] and ll[1] > ll[2]
    assert lik.last_n_eff > 1000


def test_fresh_matches_reweight(emulator):
    obs = observed()
    cells = cells_for(obs)
    kw = dict(emulator_error="none", n_stars=40_000, contamination=None)
    a = CMDLikelihood(cells, obs, emulator, population(), mags, path="reweight", **kw)
    b = CMDLikelihood(cells, obs, emulator, population(), mags, path="fresh", **kw)
    phi = {"alpha": 2.35, "mu_age": 0.5}
    assert np.allclose(a.cell_probabilities(phi)[0], b.cell_probabilities(phi)[0], atol=0.01)


def test_narrow_population_warns(emulator):
    obs = observed()
    narrow = Population(INPUTS, {"mass": PowerLaw("alpha", 0.5, 3.0), "age": Gaussian("mu_age", 0.001, 0.1, 1.0)})
    lik = CMDLikelihood(cells_for(obs), obs, emulator, narrow, mags, emulator_error="none", n_stars=5000)
    with pytest.warns(RuntimeWarning):
        lik.cell_probabilities({"alpha": 2.35, "mu_age": 0.5, "contamination": 0.0})


@pytest.mark.parametrize("treatment", ["marginalise", "plugin"])
@pytest.mark.parametrize("kind", ["multinomial", "poisson"])
def test_emulator_error_treatments(emulator, treatment, kind):
    obs = observed(n=1000)
    lik = CMDLikelihood(cells_for(obs), obs, emulator, population(), mags, emulator_error=treatment, kind=kind,
                        n_stars=10_000, n_realisations=10, total=len(obs),
                        photometric_error=lambda p: np.full(p.shape, 0.02), n_error_draws=3,
                        completeness=lambda p: np.clip(1.5 - 0.1 * p[:, 1], 0, 1))
    phi = {"alpha": 2.35, "mu_age": 0.5, "contamination": 0.01}
    assert np.isfinite(lik.log_likelihood(phi))
    assert np.all(lik.cell_spread(phi) >= 0)
    assert lik.goodness_of_fit(phi) > 0


def test_contamination_fit_bounds(emulator):
    obs = observed(n=500)
    lik = CMDLikelihood(cells_for(obs), obs, emulator, population(), mags, emulator_error="none", n_stars=5000)
    assert lik.log_likelihood({"alpha": 2.35, "mu_age": 0.5, "contamination": 1.5}) == -np.inf


@pytest.fixture(scope="module")
def dropout_emulator():
    # a small MC-dropout network: its realisations depend on the seed (random-forest trees do not)
    rng = np.random.default_rng(4)
    m = np.exp(rng.uniform(np.log(0.5), np.log(3.0), 300))
    a = rng.uniform(0.1, 1.0, 300)
    c, g = truth(m, a)
    nn = ModelSpec("neural_network", n_members=2, options={"hidden": [16], "dropout": 0.2, "max_epochs": 30,
                                                           "device": "cpu"})
    em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=nn, classifier=None, component_options={"min_runs": 5},
                  random_state=0)
    em.add_data(pd.DataFrame({"mass": m, "age": a, "colour": c, "mag": g, "run": [f"r{i}" for i in range(300)]}))
    em.train()
    return em


@pytest.mark.parametrize("treatment", ["marginalise", "plugin"])
def test_fresh_path_realisations_fixed_across_calls(dropout_emulator, treatment):
    # the same phi gives the same value on every call: the realisations are fixed functions of theta
    obs = observed(n=500)
    lik = CMDLikelihood(cells_for(obs), obs, dropout_emulator, population(), mags, emulator_error=treatment,
                        path="fresh", n_stars=2000, n_realisations=5, contamination=0.01)
    phi = {"alpha": 2.35, "mu_age": 0.5}
    first = lik.log_likelihood(phi)
    lik.log_likelihood({"alpha": 2.0, "mu_age": 0.4})
    assert lik.log_likelihood(phi) == first
