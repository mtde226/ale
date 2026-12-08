"""
Samplers and space-filling designs for active learning (and, later, inference).

Every sampler walks the unit box [0, 1]^d of a ParameterSet (to_unit /
from_unit), so each parameter moves in its own spacing (log for log-spaced
parameters, the real spacing of discrete steps, equal bins for categories);
points outside the box have log density -inf. Targets are evaluated for all
walkers at once (one batched emulator call per step).

* StretchSampler: affine-invariant ensemble sampler, stretch move (Goodman &
  Weare 2010; the emcee algorithm, Foreman-Mackey et al. 2013). Default.
* ParallelTempering: a custom rebuild of PT-MCMC on the stretch move: an
  ensemble at each temperature, swaps between adjacent temperatures and an
  optional adaptive ladder (Vousden, Farr & Mandel 2016). All temperatures
  are evaluated in one call.
* SMC: tempered sequential Monte Carlo sampler (Del Moral, Doucet & Jasra
  2006) with adaptive temperature steps and stretch-move rejuvenation.
* SobolStream: scrambled Sobol points continuing across rounds (state saved).
* maximin_lhs, random_points, gap_filling: space-filling designs.
* Diagnostics: integrated autocorrelation time, effective sample size,
  split-R-hat, acceptance fraction and walker spread.

Methodology (discussed): stretch move as default, custom PT, SMC, Sobol
continuing across rounds, maximin Latin hypercube seed, convergence needed
only for the stopping test (warning-only checks every round). See
"Necessary reading".
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

#: Recommended minimum chain length in autocorrelation times (emcee guidance).
MIN_TAU_MULTIPLE = 50


def _inside(x) -> np.ndarray:
    return np.all((x >= 0.0) & (x <= 1.0), axis=-1)


def _evaluate(fn, x) -> np.ndarray:
    """Evaluate fn on the points inside the unit box; -inf outside."""
    out = np.full(x.shape[0], -np.inf)
    ok = _inside(x)
    if ok.any():
        values = np.asarray(fn(x[ok]), dtype=float)
        out[ok] = np.where(np.isnan(values), -np.inf, values)
    return out


# ======================================================================
# Stretch-move ensemble sampler
# ======================================================================

# Methodology [NR-21] (discussed): default candidate sampler: affine-invariant stretch move. See
#   docs/necessary_reading.md.
class StretchSampler:
    """
    Affine-invariant ensemble sampler with the stretch move.

    For a walker X_k, a partner X_j is drawn from the complementary half of
    the ensemble and the proposal is Y = X_j + z (X_k - X_j), with z drawn
    from g(z) proportional to 1/sqrt(z) on [1/a, a]. It is accepted with
    probability min(1, z^(d-1) p(Y) / p(X_k)). Updating the two halves in
    turn keeps detailed balance and allows the whole half to be evaluated in
    one batched call. Needs no proposal covariance (unlike the original
    PTMCMCSampler setup) and adapts to the target's shape.

    Parameters
    ----------
    log_prob : callable
        (W, d) unit-box points -> (W,) log densities.
    n_dim : int
    a : float, optional
        Stretch scale. Default 2.
    rng : seed or Generator
    """

    def __init__(self, log_prob: Callable, n_dim: int, a: float = 2.0, rng=None):
        if a <= 1:
            raise ValueError("The stretch scale a must be > 1.")
        self.log_prob, self.n_dim, self.a = log_prob, int(n_dim), float(a)
        self.rng = np.random.default_rng(rng)

    def _z(self, n):
        # inverse-CDF draw from g(z) ~ 1/sqrt(z) on [1/a, a]
        u = self.rng.random(n)
        return ((self.a - 1.0) * u + 1.0) ** 2 / self.a

    def step(self, x, lp):
        """One sweep over both halves; returns (x, lp, accepted (W,) bool)."""
        W = x.shape[0]
        accepted = np.zeros(W, dtype=bool)
        halves = (np.arange(0, W, 2), np.arange(1, W, 2))
        for first, other in (halves, halves[::-1]):
            if other.size == 0:
                continue
            partners = x[self.rng.choice(other, first.size)]
            z = self._z(first.size)
            proposal = partners + z[:, None] * (x[first] - partners)
            lp_new = _evaluate(self.log_prob, proposal)
            with np.errstate(invalid="ignore", over="ignore"):
                log_ratio = (self.n_dim - 1) * np.log(z) + lp_new - lp[first]
            take = np.log(self.rng.random(first.size)) < np.where(np.isnan(log_ratio), -np.inf, log_ratio)
            x[first[take]], lp[first[take]] = proposal[take], lp_new[take]
            accepted[first[take]] = True
        return x, lp, accepted

    def run(self, x0, n_steps: int, thin: int = 1) -> dict:
        """
        Run from initial walker positions x0 (W, d). W should be at least
        2 d (more is better). Returns {"chain": (n_kept, W, d), "log_prob":
        (n_kept, W), "acceptance": (W,) fraction, "last": (W, d),
        "last_log_prob": (W,)}.
        """
        x = np.array(x0, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_dim:
            raise ValueError(f"x0 must be (n_walkers, {self.n_dim}).")
        if x.shape[0] < 2 * self.n_dim:
            raise ValueError(f"Use at least 2 * n_dim = {2 * self.n_dim} walkers (got {x.shape[0]}).")
        lp = _evaluate(self.log_prob, x)
        keep_x, keep_lp = [], []
        accepted = np.zeros(x.shape[0])
        for t in range(int(n_steps)):
            x, lp, acc = self.step(x, lp)
            accepted += acc
            if (t + 1) % thin == 0:
                keep_x.append(x.copy())
                keep_lp.append(lp.copy())
        return {"chain": np.array(keep_x), "log_prob": np.array(keep_lp),
                "acceptance": accepted / max(int(n_steps), 1), "last": x, "last_log_prob": lp}


# ======================================================================
# Parallel tempering on the stretch move
# ======================================================================

# Methodology [NR-21] (discussed): PT-MCMC rebuilt on the stretch move (custom, adaptive ladder). See
#   docs/necessary_reading.md.
class ParallelTempering:
    """
    Parallel-tempering ensemble sampler (custom rebuild; Vousden, Farr &
    Mandel 2016 for the ensemble version and the adaptive ladder).

    Each temperature T_i = 1/beta_i has its own ensemble targeting
    p(theta) L(theta)^beta_i; beta_0 = 1 is the target. After each stretch
    sweep, adjacent temperatures swap walkers with probability
    min(1, exp((beta_i - beta_j)(log L_j - log L_i))). With adapt=True the
    ladder adapts to equalise swap acceptance between neighbours:
    log(T_i - T_{i-1}) += kappa(t) (A_{i-1} - A_i), with
    kappa(t) = (1/nu) t0 / (t + t0).

    Parameters
    ----------
    log_parts : callable
        (W, d) unit points -> (log_prior (W,), log_like (W,)); "like" is the
        tempered part (for the acquisition target, everything but the prior).
    n_dim : int
    n_temps : int, optional
        Number of temperatures. Default 4.
    t_max : float, optional
        Hottest temperature of the initial geometric ladder. Default 50.
    adapt : bool, optional
        Adapt the ladder. Default True.
    """

    def __init__(self, log_parts: Callable, n_dim: int, n_temps: int = 4, t_max: float = 50.0,
                 adapt: bool = True, a: float = 2.0, adapt_lag: float = 1000.0, adapt_rate: float = 100.0, rng=None):
        if n_temps < 1:
            raise ValueError("n_temps must be at least 1.")
        self.log_parts, self.n_dim, self.n_temps = log_parts, int(n_dim), int(n_temps)
        self.betas = 1.0 / np.geomspace(1.0, t_max, n_temps) if n_temps > 1 else np.ones(1)
        self.adapt, self.a, self.t0, self.nu = adapt, float(a), float(adapt_lag), float(adapt_rate)
        self.rng = np.random.default_rng(rng)
        self.swap_acceptance = np.zeros(max(n_temps - 1, 0))

    def _parts(self, x):
        lpr, ll = np.full(x.shape[0], -np.inf), np.full(x.shape[0], -np.inf)
        ok = _inside(x)
        if ok.any():
            a, b = self.log_parts(x[ok])
            lpr[ok] = np.where(np.isnan(a), -np.inf, a)
            ll[ok] = np.where(np.isnan(b), -np.inf, b)
        return lpr, ll

    def run(self, x0, n_steps: int, thin: int = 1) -> dict:
        """
        x0 : (n_temps, W, d) or (W, d) (copied to every temperature).
        Returns the beta = 1 chain as StretchSampler.run does, plus "betas"
        and "swap_acceptance".
        """
        x = np.array(x0, dtype=float)
        if x.ndim == 2:
            x = np.repeat(x[None], self.n_temps, axis=0)
        T, W, d = x.shape
        if W < 2 * d:
            raise ValueError(f"Use at least 2 * n_dim = {2 * d} walkers per temperature.")
        flat = x.reshape(-1, d)
        lpr, ll = self._parts(flat)
        lpr, ll = lpr.reshape(T, W), ll.reshape(T, W)
        accepted = np.zeros(W)
        swaps, tries = np.zeros(max(T - 1, 0)), 0
        keep_x, keep_lp = [], []
        halves = (np.arange(0, W, 2), np.arange(1, W, 2))
        for t in range(int(n_steps)):
            for first, other in (halves, halves[::-1]):
                partners = x[:, self.rng.choice(other, first.size)]                      # (T, h, d)
                u = self.rng.random((T, first.size))
                z = ((self.a - 1.0) * u + 1.0) ** 2 / self.a
                proposal = partners + z[..., None] * (x[:, first] - partners)
                p_lpr, p_ll = self._parts(proposal.reshape(-1, d))
                p_lpr, p_ll = p_lpr.reshape(T, -1), p_ll.reshape(T, -1)
                b = self.betas[:, None]
                with np.errstate(invalid="ignore", over="ignore"):
                    new = np.where(np.isfinite(p_lpr), p_lpr + b * p_ll, -np.inf)
                    old = lpr[:, first] + b * ll[:, first]
                    log_ratio = (d - 1) * np.log(z) + new - old
                take = np.log(self.rng.random(log_ratio.shape)) < np.where(np.isnan(log_ratio), -np.inf, log_ratio)
                ti, wi = np.nonzero(take)
                x[ti, first[wi]] = proposal[ti, wi]
                lpr[ti, first[wi]], ll[ti, first[wi]] = p_lpr[ti, wi], p_ll[ti, wi]
                accepted[first[wi[ti == 0]]] += 1
            if T > 1:  # swaps between adjacent temperatures, coldest pair last
                tries += 1
                for i in range(T - 1, 0, -1):
                    j = i - 1
                    with np.errstate(invalid="ignore"):
                        log_a = (self.betas[j] - self.betas[i]) * (ll[i] - ll[j])
                    sw = np.log(self.rng.random(W)) < np.where(np.isnan(log_a), -np.inf, log_a)
                    swaps[j] += sw.mean()
                    for arr in (x, lpr, ll):
                        tmp = arr[i, sw].copy()
                        arr[i, sw] = arr[j, sw]
                        arr[j, sw] = tmp
                if self.adapt and T > 2:
                    rate = swaps / tries
                    kappa = self.t0 / (t + 1 + self.t0) / self.nu
                    temps = 1.0 / self.betas
                    log_dt = np.log(np.diff(temps))
                    log_dt[:-1] += kappa * (rate[:-1] - rate[1:])
                    temps = np.concatenate([[1.0], 1.0 + np.cumsum(np.exp(log_dt))])
                    self.betas = 1.0 / temps
            if (t + 1) % thin == 0:
                keep_x.append(x[0].copy())
                keep_lp.append((lpr[0] + ll[0]).copy())
        self.swap_acceptance = swaps / max(tries, 1)
        return {"chain": np.array(keep_x), "log_prob": np.array(keep_lp), "acceptance": accepted / max(n_steps, 1),
                "last": x[0].copy(), "last_log_prob": lpr[0] + ll[0], "last_all": x.copy(),
                "betas": self.betas.copy(), "swap_acceptance": self.swap_acceptance.copy()}


# ======================================================================
# Sequential Monte Carlo
# ======================================================================

# Methodology [NR-21] (discussed): tempered SMC sampler. See docs/necessary_reading.md.
class SMC:
    """
    Tempered SMC sampler (Del Moral, Doucet & Jasra 2006): particles move
    from the prior (beta = 0) to the target (beta = 1) through
    p(theta) L(theta)^beta. Each step chooses the next beta by bisection so
    the effective sample size of the incremental weights stays at
    ``ess_fraction`` of the particles, resamples (systematic), and
    rejuvenates with ``n_moves`` stretch sweeps at the new beta. The output
    is already a population, usable directly as a candidate pool.

    Parameters
    ----------
    log_parts : callable, as for ParallelTempering.
    prior_draw : callable
        n -> (n, d) unit-box draws from the prior.
    """

    def __init__(self, log_parts: Callable, prior_draw: Callable, n_dim: int, ess_fraction: float = 0.5,
                 n_moves: int = 5, max_stages: int = 200, rng=None):
        self.log_parts, self.prior_draw, self.n_dim = log_parts, prior_draw, int(n_dim)
        self.ess_fraction, self.n_moves, self.max_stages = float(ess_fraction), int(n_moves), int(max_stages)
        self.rng = np.random.default_rng(rng)

    @staticmethod
    def _ess(log_w):
        w = np.exp(log_w - np.max(log_w))
        return w.sum() ** 2 / np.sum(w ** 2)

    def _systematic(self, log_w):
        w = np.exp(log_w - np.max(log_w))
        w /= w.sum()
        n = w.size
        positions = (self.rng.random() + np.arange(n)) / n
        return np.minimum(np.searchsorted(np.cumsum(w), positions), n - 1)

    def run(self, n_particles: int) -> dict:
        """Returns {"particles": (n, d), "log_like": (n,), "betas": [...], "log_evidence": float}."""
        n = int(n_particles)
        if n < 2 * self.n_dim:
            raise ValueError(f"Use at least 2 * n_dim = {2 * self.n_dim} particles.")
        x = np.asarray(self.prior_draw(n), dtype=float)

        def parts(u):
            lpr, ll = np.full(u.shape[0], -np.inf), np.full(u.shape[0], -np.inf)
            ok = _inside(u)
            if ok.any():
                a, b = self.log_parts(u[ok])
                lpr[ok], ll[ok] = a, b
            return np.where(np.isnan(lpr), -np.inf, lpr), np.where(np.isnan(ll), -np.inf, ll)

        lpr, ll = parts(x)
        beta, betas, log_z = 0.0, [0.0], 0.0
        for _ in range(self.max_stages):
            if beta >= 1.0:
                break
            finite = np.isfinite(ll)
            target = self.ess_fraction * n

            def ess_at(b):
                return self._ess(np.where(finite, (b - beta) * ll, -np.inf))

            lo, hi = beta, 1.0
            if ess_at(1.0) >= target:
                new = 1.0
            else:
                for _ in range(50):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if ess_at(mid) >= target else (lo, mid)
                new = max(lo, beta + 1e-6)
            log_w = np.where(finite, (new - beta) * ll, -np.inf)
            m = np.max(log_w)
            log_z += m + math.log(np.mean(np.exp(log_w - m)))
            idx = self._systematic(log_w)
            x, lpr, ll = x[idx], lpr[idx], ll[idx]
            beta = new
            betas.append(beta)
            b = beta
            mover = StretchSampler(lambda u: (lambda a: a[0] + b * a[1])(parts(u)), self.n_dim, rng=self.rng)
            lp = np.where(np.isfinite(lpr), lpr + b * ll, -np.inf)
            for _ in range(self.n_moves):
                x, lp, _ = mover.step(x, lp)
            lpr, ll = parts(x)
        return {"particles": x, "log_like": ll, "betas": betas, "log_evidence": log_z}


# ======================================================================
# Space-filling designs
# ======================================================================

# Methodology [NR-21] (discussed): scrambled Sobol continuing across rounds. See docs/necessary_reading.md.
class SobolStream:
    """
    Scrambled Sobol points that continue across rounds: each draw takes the
    next points of the same sequence, so the union of all rounds stays low
    discrepancy (independent sequences would overlap and leave gaps). The
    state is (seed, number drawn); restore with from_state.
    """

    def __init__(self, n_dim: int, seed: int = 0, drawn: int = 0):
        from scipy.stats import qmc
        self.n_dim, self.seed, self.drawn = int(n_dim), int(seed), 0
        try:
            self._engine = qmc.Sobol(d=self.n_dim, scramble=True, rng=np.random.default_rng(self.seed))
        except TypeError:
            self._engine = qmc.Sobol(d=self.n_dim, scramble=True, seed=np.random.default_rng(self.seed))
        if drawn:
            self._engine.fast_forward(int(drawn))
            self.drawn = int(drawn)

    def draw(self, n: int) -> np.ndarray:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # balance warnings for n not a power of 2
            out = self._engine.random(int(n))
        self.drawn += int(n)
        return out

    def state(self) -> dict:
        return {"n_dim": self.n_dim, "seed": self.seed, "drawn": self.drawn}

    @classmethod
    def from_state(cls, state: dict) -> "SobolStream":
        return cls(state["n_dim"], state["seed"], state["drawn"])


def random_points(n: int, n_dim: int, rng=None) -> np.ndarray:
    """Independent uniform points in the unit box (the baseline)."""
    return np.random.default_rng(rng).random((int(n), int(n_dim)))


# Methodology [NR-32] (discussed): maximin Latin hypercube (the seed). See docs/necessary_reading.md.
def maximin_lhs(n: int, n_dim: int, rng=None, trials: int = 20, swaps: int = 0) -> np.ndarray:
    """
    Maximin Latin hypercube (Morris & Mitchell 1995; McKay, Beckman &
    Conover 1979 for the Latin hypercube): of ``trials`` random Latin
    hypercubes, the one whose smallest distance between any two points is
    largest; then, optionally, ``swaps`` random within-column swaps kept when
    they increase that distance. Points are at random positions within their
    strata.
    """
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(rng)
    n, d = int(n), int(n_dim)

    def one():
        cut = (np.argsort(rng.random((d, n)), axis=1).T + rng.random((n, d))) / n
        return cut

    def min_dist(x):
        if len(x) < 2:
            return np.inf
        dist, _ = cKDTree(x).query(x, k=2)
        return dist[:, 1].min()

    best, best_d = None, -1.0
    for _ in range(max(1, int(trials))):
        x = one()
        dd = min_dist(x)
        if dd > best_d:
            best, best_d = x, dd
    for _ in range(int(swaps)):
        i, j = rng.choice(n, 2, replace=False)
        k = rng.integers(d)
        trial = best.copy()
        trial[[i, j], k] = trial[[j, i], k]
        dd = min_dist(trial)
        if dd > best_d:
            best, best_d = trial, dd
    return best


def gap_filling(candidates, existing, k: int) -> np.ndarray:
    """
    Indices of k candidates chosen one by one as the candidate farthest from
    every existing point and every point chosen so far (greedy maximin).
    """
    candidates = np.asarray(candidates, float)
    existing = np.asarray(existing, float).reshape(-1, candidates.shape[1])
    if len(existing):
        from scipy.spatial import cKDTree
        nearest, _ = cKDTree(existing).query(candidates)
    else:
        nearest = np.full(len(candidates), np.inf)
    chosen = []
    for _ in range(min(int(k), len(candidates))):
        masked = nearest.copy()
        masked[chosen] = -np.inf
        i = int(np.argmax(masked))
        chosen.append(i)
        nearest = np.minimum(nearest, np.linalg.norm(candidates - candidates[i], axis=1))
    return np.array(chosen, dtype=int)


# ======================================================================
# Diagnostics
# ======================================================================

def _autocorr_1d(x):
    n = x.size
    f = np.fft.rfft(x - x.mean(), n=2 * n)
    acf = np.fft.irfft(f * np.conjugate(f))[:n]
    return acf / acf[0] if acf[0] > 0 else np.zeros(n)


# Methodology [NR-22] (discussed): convergence diagnostics, needed only for the stopping test. See
#   docs/necessary_reading.md.
def autocorrelation_time(chain, c: float = 5.0) -> np.ndarray:
    """
    Integrated autocorrelation time per parameter, (d,), from a chain
    (n_steps, W, d): the walkers' normalised autocorrelation functions are
    averaged, then summed up to Sokal's automatic window M, the smallest M
    with M >= c tau(M) (the emcee estimator; Foreman-Mackey et al. 2013,
    Sokal 1997). Unreliable when n_steps < 50 tau.
    """
    chain = np.asarray(chain, float)
    n, W, d = chain.shape
    out = np.empty(d)
    for j in range(d):
        rho = np.mean([_autocorr_1d(chain[:, w, j]) for w in range(W)], axis=0)
        taus = 2.0 * np.cumsum(rho) - 1.0
        window = np.arange(len(taus)) < c * taus
        m = int(np.argmin(window)) if not window.all() else len(taus) - 1
        out[j] = max(taus[m], 1.0)
    return out


def effective_sample_size(chain, tau=None) -> float:
    """N_eff = W * n_steps / tau, with tau the largest autocorrelation time."""
    chain = np.asarray(chain)
    tau = autocorrelation_time(chain) if tau is None else np.asarray(tau)
    return float(chain.shape[0] * chain.shape[1] / np.max(tau))


def split_rhat(chain) -> np.ndarray:
    """
    Split-R-hat per parameter (Gelman et al. 2013): each walker's chain is
    split in two halves, and R-hat compares within- and between-half
    variances. Values near 1 (below about 1.01-1.05) indicate the walkers
    agree. With ensemble samplers the walkers are not independent chains, so
    treat this as a check, not a proof.
    """
    chain = np.asarray(chain, float)
    n = chain.shape[0] // 2
    if n < 2:
        return np.full(chain.shape[2], np.nan)
    halves = np.concatenate([chain[:n], chain[n:2 * n]], axis=1)       # (n, 2W, d)
    means = halves.mean(axis=0)
    within = halves.var(axis=0, ddof=1).mean(axis=0)
    between = n * means.var(axis=0, ddof=1)
    var_hat = (n - 1) / n * within + between / n
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(var_hat / within)


def walker_spread(x) -> np.ndarray:
    """Std of the walkers per unit-box coordinate (a uniform spread over [0, 1] is about 0.29)."""
    return np.asarray(x, float).std(axis=0)


def chain_report(result: dict, full: bool = False) -> dict:
    """
    Checks of a sampler run. Every round: acceptance fraction and walker
    spread (warning-only). With full=True (before declaring stopping):
    autocorrelation time, effective sample size, split-R-hat, and whether the
    run reached MIN_TAU_MULTIPLE autocorrelation times.
    """
    acc = float(np.mean(result["acceptance"]))
    out = {"acceptance": acc, "spread": walker_spread(result["last"]).tolist(),
           "warnings": []}
    if acc < 0.1:
        out["warnings"].append(f"low acceptance fraction {acc:.2f}; walkers may be stuck.")
    if np.min(out["spread"]) < 1e-3:
        out["warnings"].append("walkers have collapsed in at least one coordinate.")
    if full and result["chain"].shape[0] >= 4:
        tau = autocorrelation_time(result["chain"])
        out.update({"tau": tau.tolist(), "n_eff": effective_sample_size(result["chain"], tau),
                    "rhat": split_rhat(result["chain"]).tolist(),
                    "long_enough": bool(result["chain"].shape[0] >= MIN_TAU_MULTIPLE * np.max(tau))})
    return out
