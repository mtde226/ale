"""
Population synthesis and colour-magnitude-diagram (CMD) likelihoods, for the
inference stage (not used by active learning).

Inference runs over population function parameters phi (e.g. an IMF slope,
the mean and width of a Gaussian in Z or in age); the emulator stays in the
per-star inputs theta. A Population maps phi to p(theta | phi). Observed
stars are binned into fixed Voronoi cells (built once from the observed
stars, e.g. with adaptive Voronoi binning, Cappellari & Copin 2003), so cell
areas A_b differ between cells but do not depend on phi.

P_b(phi), the probability that a synthetic star lands in cell b, is found in
one of two ways:

* "reweight" (default): emulate one fixed sample theta_i ~ q(theta) once; for
  each phi only the weights w_i = p(theta_i | phi) / q(theta_i) change, so the
  likelihood is smooth in phi and needs no emulator calls. The effective
  sample size N_eff = (sum w)^2 / sum w^2 is monitored: it drops when
  p(theta | phi) is narrow (e.g. a narrow Gaussian in age).
* "fresh": for each phi draw stars from p(theta | phi) with common random
  numbers (the same base uniforms every time, transformed by phi) and
  emulate them. Correct for narrow populations, at an emulator call per
  likelihood evaluation.

Each star's cell probabilities A_ib = integral over cell b of the photometric
error density around its emulated position (estimated with fixed error
draws), weighted by completeness, are precomputed per realisation.

Likelihoods (both implemented): multinomial, log L = sum_b n_b log P_b
(constant terms, including sum_b n_b log A_b, dropped), and Poisson,
lambda_b = Lambda P_b, log L = sum_b [n_b log lambda_b - lambda_b - log n_b!].
Contamination: P_b <- (1 - eps) P_b + eps u_b, with u_b = A_b / A_W (uniform
in the window) or a control-field distribution; eps fitted (a parameter of
phi; Hogg, Bovy & Lang 2010), taken from a control field, or fixed.

Emulator error must be chosen explicitly (the decision was deferred to the
inference stage): "none" (the emulator mean), "marginalise" (average the
likelihood over realisations) or "plugin" (mean probabilities with an
over-dispersed count model: Dirichlet-multinomial or negative binomial).

Methodology (discussed): multinomial vs Poisson, cell areas constant in phi,
reweighting vs fresh draws, photometric errors and completeness from
artificial-star tests as user inputs, fixed distance and extinction applied
in the user's magnitude function, contamination options. See "Necessary
reading": Dolphin (2002), Cappellari & Copin (2003), Barlow & Beeston
(1993), Hogg, Bovy & Lang (2010), Schaap & van de Weygaert (2000).
"""

from __future__ import annotations

import math
import warnings
from typing import Callable, Optional, Sequence, Union

import numpy as np

EMULATOR_ERROR = ("none", "marginalise", "plugin")
PATHS = ("reweight", "fresh")
KINDS = ("multinomial", "poisson")


# ======================================================================
# Population distributions (per input; common random numbers via inverse CDFs)
# ======================================================================

class Distribution:
    """A distribution of one emulator input given population parameters phi (a dict)."""

    def log_density(self, x, phi) -> np.ndarray:
        raise NotImplementedError

    def from_uniform(self, u, phi) -> np.ndarray:
        """Inverse CDF: maps fixed base uniforms u to draws (common random numbers)."""
        raise NotImplementedError


class Fixed(Distribution):
    """A fixed value (log density 0; for inputs not varied by the population)."""

    def __init__(self, value):
        self.value = value

    def log_density(self, x, phi):
        return np.zeros(np.shape(x)[0])

    def from_uniform(self, u, phi):
        return np.full(np.shape(u)[0], self.value)


class Uniform(Distribution):
    def __init__(self, lower: float, upper: float):
        self.lower, self.upper = float(lower), float(upper)

    def log_density(self, x, phi):
        x = np.asarray(x, float)
        inside = (x >= self.lower) & (x <= self.upper)
        return np.where(inside, -math.log(self.upper - self.lower), -np.inf)

    def from_uniform(self, u, phi):
        return self.lower + np.asarray(u) * (self.upper - self.lower)


class PowerLaw(Distribution):
    """
    p(m) proportional to m^-alpha on [lower, upper] (e.g. a Salpeter IMF,
    alpha = 2.35; Salpeter 1955). ``alpha`` is the name of the phi entry (or
    a number).
    """

    def __init__(self, alpha: Union[str, float], lower: float, upper: float):
        self.alpha, self.lower, self.upper = alpha, float(lower), float(upper)

    def _a(self, phi):
        return float(phi[self.alpha]) if isinstance(self.alpha, str) else float(self.alpha)

    def _norm(self, a):
        if abs(a - 1.0) < 1e-12:
            return math.log(math.log(self.upper / self.lower))
        return math.log((self.upper ** (1 - a) - self.lower ** (1 - a)) / (1 - a))

    def log_density(self, x, phi):
        a = self._a(phi)
        x = np.asarray(x, float)
        inside = (x >= self.lower) & (x <= self.upper)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(inside, -a * np.log(x) - self._norm(a), -np.inf)

    def from_uniform(self, u, phi):
        a = self._a(phi)
        u = np.asarray(u, float)
        if abs(a - 1.0) < 1e-12:
            return self.lower * (self.upper / self.lower) ** u
        lo, hi = self.lower ** (1 - a), self.upper ** (1 - a)
        return (lo + u * (hi - lo)) ** (1 / (1 - a))


class Gaussian(Distribution):
    """
    A Gaussian truncated to [lower, upper]; ``mu`` and ``sigma`` name phi
    entries (or are numbers), e.g. a Gaussian metallicity, helium abundance
    or a narrow Gaussian in age.
    """

    def __init__(self, mu: Union[str, float], sigma: Union[str, float], lower: float = -np.inf,
                 upper: float = np.inf):
        self.mu, self.sigma, self.lower, self.upper = mu, sigma, float(lower), float(upper)

    def _p(self, phi):
        get = lambda v: float(phi[v]) if isinstance(v, str) else float(v)  # noqa: E731
        return get(self.mu), get(self.sigma)

    def log_density(self, x, phi):
        from scipy.stats import truncnorm
        mu, s = self._p(phi)
        a, b = (self.lower - mu) / s, (self.upper - mu) / s
        return truncnorm.logpdf(np.asarray(x, float), a, b, loc=mu, scale=s)

    def from_uniform(self, u, phi):
        from scipy.stats import truncnorm
        mu, s = self._p(phi)
        a, b = (self.lower - mu) / s, (self.upper - mu) / s
        return truncnorm.ppf(np.clip(np.asarray(u, float), 1e-12, 1 - 1e-12), a, b, loc=mu, scale=s)


# Methodology [NR-38] (discussed): population layer: function parameters phi map to p(theta | phi). See
#   docs/necessary_reading.md.
class Population:
    """
    p(theta | phi) as a product of independent per-input distributions.

    Parameters
    ----------
    inputs : ParameterSet
        The emulator's inputs.
    distributions : dict
        Input name -> Distribution. Inputs left out are fixed at the
        ParameterSet centre (give Fixed(...) to choose the value).
    """

    def __init__(self, inputs, distributions: dict):
        self.inputs = inputs
        unknown = [n for n in distributions if n not in inputs]
        if unknown:
            raise ValueError(f"Distributions for unknown inputs {unknown}.")
        centre = inputs.center()
        self.distributions = {n: distributions.get(n, Fixed(centre[inputs.index(n)])) for n in inputs.names}

    def log_density(self, theta, phi) -> np.ndarray:
        theta = np.asarray(theta)
        total = np.zeros(theta.shape[0])
        for j, n in enumerate(self.inputs.names):
            total = total + self.distributions[n].log_density(theta[:, j], phi)
        return total

    def sample(self, phi, n: int = None, uniforms=None, rng=None) -> np.ndarray:
        """Draws from p(theta | phi); pass fixed ``uniforms`` (n, d) for common random numbers."""
        if uniforms is None:
            uniforms = np.random.default_rng(rng).random((int(n), len(self.inputs)))
        out = np.empty(uniforms.shape, dtype=float if self.inputs.is_numeric else object)
        for j, name in enumerate(self.inputs.names):
            out[:, j] = self.distributions[name].from_uniform(uniforms[:, j], phi)
        return out


def _unit_box_log_density(inputs, theta) -> np.ndarray:
    """
    Log density, per unit of each parameter's value (the measure the
    Population densities use), of points drawn uniformly in the unit box:
    for a continuous parameter u = (x - lo) / (hi - lo), or ln(x / lo) /
    ln(hi / lo) when log-spaced, so q(x) = |du/dx|. Discrete and categorical
    parameters contribute their (equal-frequency) probabilities, a constant.
    """
    theta = np.asarray(theta)
    total = np.zeros(theta.shape[0])
    for j, p in enumerate(inputs):
        if not p.is_continuous:
            continue
        x = np.asarray(theta[:, j], float)
        if p.log_space:
            total -= np.log(x * math.log(p.upper / p.lower))
        else:
            total -= math.log(p.upper - p.lower)
    return total


# ======================================================================
# Voronoi cells
# ======================================================================

# Methodology [NR-38] (discussed): fixed Voronoi cells from the observed stars; areas constant in phi. See
#   docs/necessary_reading.md.
class VoronoiCells:
    """
    Fixed Voronoi cells in the CMD plane, from generator points (e.g. the
    output of adaptive Voronoi binning of the observed stars), clipped to a
    fixed rectangular window. A point belongs to the cell of its nearest
    generator. Areas are estimated by Monte Carlo over the window (they only
    enter through the contamination term).
    """

    def __init__(self, generators, window: Sequence[float], n_area: int = 1_000_000, rng=0):
        from scipy.spatial import cKDTree
        self.generators = np.asarray(generators, float)
        if self.generators.ndim != 2 or self.generators.shape[1] != 2:
            raise ValueError("generators must be (B, 2) points in the CMD plane.")
        self.window = tuple(float(v) for v in window)  # (x_min, x_max, y_min, y_max)
        x0, x1, y0, y1 = self.window
        if not (x1 > x0 and y1 > y0):
            raise ValueError("window must be (x_min, x_max, y_min, y_max) with max > min.")
        self.tree = cKDTree(self.generators)
        self.n_cells = len(self.generators)
        u = np.random.default_rng(rng).random((int(n_area), 2))
        pts = np.column_stack([x0 + u[:, 0] * (x1 - x0), y0 + u[:, 1] * (y1 - y0)])
        counts = np.bincount(self.assign(pts), minlength=self.n_cells)
        self.window_area = (x1 - x0) * (y1 - y0)
        self.areas = counts / len(pts) * self.window_area

    def inside(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float)
        x0, x1, y0, y1 = self.window
        return (xy[..., 0] >= x0) & (xy[..., 0] <= x1) & (xy[..., 1] >= y0) & (xy[..., 1] <= y1)

    def assign(self, xy) -> np.ndarray:
        """Cell index of each point (-1 outside the window or not finite)."""
        xy = np.asarray(xy, float)
        out = np.full(len(xy), -1)
        ok = self.inside(xy) & np.all(np.isfinite(xy), axis=1)
        if ok.any():
            out[ok] = self.tree.query(xy[ok])[1]
        return out

    def counts(self, xy) -> np.ndarray:
        c = self.assign(xy)
        return np.bincount(c[c >= 0], minlength=self.n_cells)


# ======================================================================
# The CMD likelihood
# ======================================================================

# Methodology [NR-38] (discussed): multinomial / Poisson likelihoods, reweighting / fresh draws, contamination,
#   emulator error; magnitudes from MESA custom colors with fixed distance and extinction (NR-39). See
#   docs/necessary_reading.md.
class CMDLikelihood:
    """
    Likelihood of an observed CMD given population parameters phi.

    Parameters
    ----------
    cells : VoronoiCells
    observed : (N_obs, 2) array
        Observed stars' (colour, magnitude) positions.
    emulator : Emulator
    population : Population
    magnitudes : callable
        dict of physical outputs (name -> (n,) array) -> (n, 2) CMD positions,
        e.g. (B - V, V + distance modulus + A_V). Distance and extinction are
        fixed and applied here.
    emulator_error : {"none", "marginalise", "plugin"}
        Required (no default; see the module docstring).
    kind : {"multinomial", "poisson"}, optional
        Default "multinomial".
    path : {"reweight", "fresh"}, optional
        Default "reweight".
    n_stars : int
        Synthetic stars (fixed sample, or per fresh draw). Default 100000.
    proposal : Population or callable, optional
        Reweighting: q(theta). A Population evaluated at ``proposal_phi``,
        or default: uniform in each input's own spacing (the unit box;
        uniform in log for log-spaced inputs).
    photometric_error : callable, optional
        (n, 2) positions -> (n, 2) Gaussian sigmas of colour and magnitude
        (from artificial-star tests). Default None (no errors).
    completeness : callable, optional
        (n, 2) positions -> (n,) detection probability. Default None (1).
    n_error_draws : int
        Fixed error draws per star. Default 20.
    contamination : "fit", float or None
        "fit": phi["contamination"] is the fraction eps (default); a number:
        fixed eps; None: no contamination term.
    control : (B,) array, optional
        Contaminant cell probabilities from a control field (default uniform
        in the window, A_b / A_W).
    total : "fit" or float, optional
        Poisson only: expected total Lambda; "fit" reads phi["total"].
    n_realisations : int
        Emulator realisations for "marginalise" / "plugin". Default 30.
    classes : {"hard", "marginalised"}
        Synthetic stars use their predicted class's expert (default), or
        deposit weight p_k at each class k's expert position.
    """

    def __init__(self, cells: VoronoiCells, observed, emulator, population: Population, magnitudes: Callable,
                 emulator_error: str, kind: str = "multinomial", path: str = "reweight", n_stars: int = 100_000,
                 proposal=None, proposal_phi: Optional[dict] = None, photometric_error: Optional[Callable] = None,
                 completeness: Optional[Callable] = None, n_error_draws: int = 20, contamination="fit",
                 control=None, total="fit", n_realisations: int = 30, classes: str = "hard",
                 min_n_eff: float = 1000.0, rng=0):
        if emulator_error not in EMULATOR_ERROR:
            raise ValueError(f"emulator_error must be one of {EMULATOR_ERROR} (a required choice).")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}.")
        if path not in PATHS:
            raise ValueError(f"path must be one of {PATHS}.")
        if classes not in ("hard", "marginalised"):
            raise ValueError("classes must be 'hard' or 'marginalised'.")
        self.cells, self.emulator, self.population = cells, emulator, population
        self.magnitudes, self.emulator_error, self.kind, self.path = magnitudes, emulator_error, kind, path
        self.photometric_error, self.completeness = photometric_error, completeness
        self.n_error_draws = int(n_error_draws) if photometric_error is not None else 1
        self.contamination, self.total, self.classes = contamination, total, classes
        self.n_realisations = 1 if emulator_error == "none" else int(n_realisations)
        self.min_n_eff = float(min_n_eff)
        self.rng = np.random.default_rng(rng)
        self.n_obs = cells.counts(np.asarray(observed, float))
        self.N_obs = int(self.n_obs.sum())
        self.uniform = cells.areas / cells.window_area
        self.control = self.uniform if control is None else np.asarray(control, float) / np.sum(control)
        self.n_stars = int(n_stars)
        self._error_draws = self.rng.standard_normal((self.n_error_draws, self.n_stars, 2))
        self._uniforms = self.rng.random((self.n_stars, len(emulator.inputs)))
        # one seed for every emulator evaluation, so realisation r is the same function of theta at every phi
        # (common random numbers); a new seed per call would make "marginalise" and "plugin" noisy in phi
        self._view_seed = int(self.rng.integers(2 ** 31))
        self.proposal, self.proposal_phi = proposal, proposal_phi or {}
        self.last_n_eff = None
        if path == "reweight":
            if proposal is None:
                self.theta = emulator.inputs.from_unit(self._uniforms)
                self.log_q = _unit_box_log_density(emulator.inputs, self.theta)
            else:
                self.theta = proposal.sample(self.proposal_phi, uniforms=self._uniforms)
                self.log_q = proposal.log_density(self.theta, self.proposal_phi)
            self.A = self._cell_matrices(self.theta)

    # ------------------------------------------------------------------

    def _positions(self, theta):
        """(R, n, C', 2) CMD positions and (R, n, C') weights per realisation (and class, if marginalised)."""
        from .active.view import ensemble_view
        R = self.n_realisations
        view = ensemble_view(self.emulator, theta, max(R, 1), self._view_seed,
                             class_samples=False, experts=self.classes == "marginalised")
        outputs = self.emulator.outputs.regression_outputs
        if self.emulator_error == "none":
            stacks = view.mean[None]                                        # (1, n, K)
        else:
            stacks = view.samples[:R]
        if self.classes == "marginalised" and view.expert_samples is not None:
            E = view.mean[None, :, None, :] if self.emulator_error == "none" else view.expert_samples[:R]
            if self.emulator_error == "none":
                E = np.nanmean(view.expert_samples, axis=0)[None]
            weights = np.nan_to_num(view.probabilities)[None].repeat(E.shape[0], axis=0)
        else:
            E = stacks[:, :, None, :]
            weights = np.ones(E.shape[:3])
        pos = np.empty(E.shape[:3] + (2,))
        for r in range(E.shape[0]):
            for k in range(E.shape[2]):
                phys = {o.name: o.inverse_transform(E[r, :, k, j]) for j, o in enumerate(outputs)}
                pos[r, :, k] = np.asarray(self.magnitudes(phys), float)
        weights = np.where(np.all(np.isfinite(pos), axis=-1), weights, 0.0)
        return pos, weights

    def _cell_matrices(self, theta):
        """Per realisation, the sparse (n, B) matrix of completeness-weighted cell probabilities A_ib."""
        from scipy.sparse import coo_matrix
        pos, w = self._positions(theta)
        n, B = len(theta), self.cells.n_cells
        out = []
        for r in range(pos.shape[0]):
            rows, cols, vals = [], [], []
            for k in range(pos.shape[2]):
                p = pos[r, :, k]
                sigma = None if self.photometric_error is None else np.asarray(self.photometric_error(p), float)
                for d in range(self.n_error_draws):
                    xy = p if sigma is None else p + sigma * self._error_draws[d, :n]
                    c = self.cells.assign(xy)
                    weight = w[r, :, k] / self.n_error_draws
                    if self.completeness is not None:
                        weight = weight * np.asarray(self.completeness(xy), float)
                    ok = (c >= 0) & (weight > 0)
                    rows.append(np.flatnonzero(ok))
                    cols.append(c[ok])
                    vals.append(weight[ok])
            out.append(coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(n, B)).tocsr())
        return out

    # ------------------------------------------------------------------

    def cell_probabilities(self, phi) -> np.ndarray:
        """(R, B) cell probabilities P_b(phi) per realisation, before contamination."""
        if self.path == "reweight":
            log_w = self.population.log_density(self.theta, phi) - self.log_q
            log_w = np.where(np.isfinite(log_w), log_w, -np.inf)
            w = np.exp(log_w - np.max(log_w))
            self.last_n_eff = float(w.sum() ** 2 / max(np.sum(w ** 2), 1e-300))
            if self.last_n_eff < self.min_n_eff:
                warnings.warn(f"Reweighting effective sample size {self.last_n_eff:.0f} < {self.min_n_eff:.0f}: "
                              "the population is too narrow for the fixed sample; use path='fresh'.",
                              RuntimeWarning, stacklevel=2)
            A = self.A
        else:
            theta = self.population.sample(phi, uniforms=self._uniforms)
            w = np.ones(len(theta))
            A = self._cell_matrices(theta)
            self.last_n_eff = float(len(theta))
        out = np.empty((len(A), self.cells.n_cells))
        for r, matrix in enumerate(A):
            mass = matrix.T @ w
            total = mass.sum()
            out[r] = mass / total if total > 0 else np.full(self.cells.n_cells, np.nan)
        return out

    def _contaminated(self, P, phi):
        if self.contamination is None:
            return P
        eps = float(phi["contamination"]) if self.contamination == "fit" else float(self.contamination)
        if not 0 <= eps < 1:
            return np.full_like(P, np.nan)
        return (1 - eps) * P + eps * self.control[None]

    def _total(self, phi):
        return float(phi["total"]) if self.total == "fit" else float(self.total)

    def _single(self, P, phi):
        from scipy.special import gammaln
        n = self.n_obs
        with np.errstate(divide="ignore", invalid="ignore"):
            logP = np.where(n > 0, np.log(P), 0.0)
        if self.kind == "multinomial":
            out = np.sum(n * logP, axis=-1)
        else:
            lam = self._total(phi) * P
            with np.errstate(divide="ignore", invalid="ignore"):
                out = np.sum(np.where(n > 0, n * np.log(lam), 0.0) - lam - gammaln(n + 1), axis=-1)
        return np.where(np.isfinite(out), out, -np.inf)

    def log_likelihood(self, phi) -> float:
        """log L(phi) (constants dropped for the multinomial), with the chosen emulator-error treatment."""
        P = self._contaminated(self.cell_probabilities(phi), phi)
        if not np.all(np.isfinite(P)):
            return -np.inf
        if self.emulator_error in ("none",) or P.shape[0] == 1:
            return float(self._single(P[0], phi))
        if self.emulator_error == "marginalise":
            ll = self._single(P, phi)
            m = np.max(ll)
            return float(m + math.log(np.mean(np.exp(ll - m)))) if np.isfinite(m) else -np.inf
        return float(self._plugin(P, phi))

    def _plugin(self, P, phi):
        """Mean probabilities with an over-dispersed count model fitted to the realisations' spread."""
        from scipy.special import gammaln
        mean, var = P.mean(axis=0), P.var(axis=0, ddof=1)
        n = self.n_obs
        if self.kind == "multinomial":
            # Dirichlet-multinomial: Var(P_b) = P_b (1 - P_b) / (alpha0 + 1), alpha0 by moments
            ok = (var > 0) & (mean > 0) & (mean < 1)
            alpha0 = np.median(mean[ok] * (1 - mean[ok]) / var[ok] - 1) if ok.any() else np.inf
            if not np.isfinite(alpha0) or alpha0 <= 0:
                return self._single(mean, phi)
            a = alpha0 * mean
            N = n.sum()
            return (gammaln(alpha0) - gammaln(N + alpha0) + np.sum(gammaln(n + a) - gammaln(a)))
        lam = self._total(phi) * mean
        var_l = self._total(phi) ** 2 * var
        out = 0.0
        for nb, lb, vb in zip(n, lam, var_l):
            if vb <= 0 or lb <= 0:
                out += (nb * math.log(lb) if nb else 0.0) - lb - gammaln(nb + 1) if lb > 0 else (-np.inf if nb else 0)
                continue
            r = lb * lb / vb                                 # negative binomial = Poisson-gamma mixture
            out += gammaln(nb + r) - gammaln(r) - gammaln(nb + 1) + r * math.log(r / (r + lb)) + \
                nb * math.log(lb / (r + lb))
        return out

    def cell_spread(self, phi) -> np.ndarray:
        """sigma_b = Std over realisations of P_b(phi): the per-cell emulator error."""
        P = self.cell_probabilities(phi)
        return P.std(axis=0, ddof=1) if P.shape[0] > 1 else np.zeros(P.shape[1])

    def goodness_of_fit(self, phi) -> float:
        """
        -2 ln PLR = 2 sum_b [lambda_b - n_b + n_b ln(n_b / lambda_b)] (Dolphin
        2002), with lambda_b = N_obs P_b for the multinomial (and the fitted
        Lambda for Poisson), with P_b averaged over the emulator realisations
        (the emulator mean when emulator_error="none").
        """
        P = self._contaminated(self.cell_probabilities(phi), phi).mean(axis=0)
        lam = (self.N_obs if self.kind == "multinomial" else self._total(phi)) * P
        n = self.n_obs
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(n > 0, n * np.log(n / lam), 0.0)
        return float(2 * np.sum(lam - n + term))
