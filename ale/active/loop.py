"""
ActiveLearning: the active-learning loop around an Emulator.

One round (a "query batch"):

1. draw approximate posterior samples (observation mode) or reference draws
   (threshold mode): where the emulator must be accurate;
2. generate candidates: a chain on the acquisition-weighted target plus a
   scrambled-Sobol share (and the user's own candidates, if given);
3. score the candidates (regression: ALC by default; classification: BALD by
   default) and combine them ("split" by default);
4. build the query batch: test runs chosen outside the acquisition (half
   gap-filling, half from the posterior / reference samples), then the
   acquisition runs, greedily with conditioning, after duplicate removal and
   merging of candidates on the same track;
5. the simulator runs the batch (callable oracle, or the user, step-wise);
6. ingest the results (thinned tracks, failures recorded), retrain (warm,
   with a full retrain every ``full_retrain_every`` rounds), and run the
   stopping pre-check; when it passes for ``consecutive`` rounds, the full
   check (full retrain, converged posterior chain).

The first batch is the Latin hypercube seed: one maximin Latin hypercube per
combination of the categorical simulator inputs, of max(1000, 10 x the
number of continuous simulator inputs) runs each.

Two oracle modes: ``run()`` with a callable ``oracle(batch) -> results``,
or step-wise ``propose_batch()`` / ``ingest(results)`` for simulators run by
hand (e.g. MESA on a cluster). The emulator is never retrained while runs are
pending (pending-run conditioning is not implemented).

Methodology (discussed): every agreed design choice is listed in
docs/active_learning_design.md; this module cites the relevant sections in
its comments. See "Necessary reading".
"""

from __future__ import annotations

import json
import math
import os
import time
import warnings
from typing import Callable, Optional, Sequence, Union

import numpy as np

from ..algorithms import EmulatorWarning
from . import samplers as smp
from . import scores as sc
from . import selection as sel
from .targets import (DEFAULT_QUANTILE, Observations, Thresholds, class_metrics, learning_curve_forecast,
                      local_class_accuracy, prior_draws, regression_statistic)
from .thinning import DEFAULT_INPUT_SCALE, DEFAULT_MIN_ROWS, DEFAULT_STEP, thin_frame
from .view import ensemble_view, mixture_samples

STATE_VERSION = 1
SAMPLERS = ("stretch", "pt", "smc", "sobol", "random", "lhs")
SELECTIONS = ("greedy", "thompson")


def _warn(message):
    warnings.warn(message, EmulatorWarning, stacklevel=3)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


class ActiveLearning:
    """
    Active learning for an Emulator (see the module docstring).

    Parameters
    ----------
    emulator : Emulator
        Must have a run-ID column (each simulator run is one track).
    age : str or sequence of str, optional
        Emulator inputs that vary within a run (not simulator inputs), e.g.
        "age". Default ("age",) if the emulator has such an input, else none.
    observations : Observations, optional
        Observation mode: the observed objects.
    thresholds : Thresholds, optional
        Threshold mode: tolerances per output. Give one or both; with both,
        the stricter applies at each reference point.
    accepted_classes : sequence, optional
        Classes the inference will accept. Default: every class whose rows
        have output values, so classes without outputs (failed or
        non-physical rows) are excluded, while a class still waiting for
        enough runs counts as accepted (it still needs accuracy). Points
        routed elsewhere have no likelihood, and are left out of the
        tolerances and the stopping test (weighted by P(accepted | theta),
        or dropped with gate="hard").
    gate : {"soft", "hard"}, optional
        How acquisition is gated by the accepted classes: weighted by
        P(accepted | theta) (default) or zero unless the predicted class is
        accepted.
    regression_heuristic : {"alc", "alm", "sigma", "ei", "pi"}, optional
        Default "alc". EI and PI need observations.
    classification_heuristic : {"bald", "least_confidence", "margin", "entropy", "softmax"}
        Default "bald".
    combine : {"split", "product", "sum", "mixture"}, optional
        Default "split".
    p : "sum", "max" or float >= 1, optional
        Power-mean order over outputs. Default 4.
    output_weights : dict, optional
        User weights per output (default 1); multiplied by the adaptive
        weights min(Q_l / target, weight_cap).
    weight_cap : float
        Default 10.
    class_priority : float
        lambda_c >= 1. Default 2.
    alpha : float, optional
        Fixed split fraction; default None (adaptive, floor alpha_floor = 0.2,
        cap alpha_cap = 0.9).
    exponents : dict, optional
        Scaling exponents of the candidate target and the product combiner:
        {"prior": s_p, "likelihood": s_L, "classification": s_c,
        "regression": s_r}, default all 1.
    sampler : {"stretch", "pt", "smc", "sobol", "random", "lhs"} or callable
        Candidate generator. Default "stretch". A callable is called as
        sampler(log_target, n_dim, n, rng) -> (n, n_dim) unit-box points.
    posterior_sampler : {"stretch", "pt", "smc"}
        Sampler for the posterior chain. Default "stretch".
    n_walkers : int, optional
        Default max(32, 4 x number of inputs), even.
    burn_in, chain_steps : int
        Steps per round for both chains (choosing runs needs
        exploration, not convergence). Defaults 200 burn-in and 10000 steps
        kept, about 100-200 autocorrelation times for a few well-behaved
        parameters; chosen so a round's sampling costs about as much as
        retraining the networks or one long simulator run. The time each
        part takes is in each round's record ("timings").
    walker_warm_start : bool
        Start each round's walkers from the previous round's. Default False.
    candidate_pool : int
        Candidates scored per round. Default 2000.
    sobol_share : float
        Share of the pool from the continuing Sobol stream. Default 0.25.
    gap_share : float
        Share of the acquisition runs chosen by gap-filling. Default 0.05.
    n_references : int
        Reference points per round (ALC, pre-check). Default 500.
    n_samples : int
        Realisations per point (30 members x 20 dropout passes). Default 600.
    batch_size : int
        Runs per query batch (after the seed). Default 100.
    selection : {"greedy", "thompson"}
        Default "greedy" (with conditioning). Thompson needs observations.
    duplicate_fraction : float
        Duplicate tolerance as a fraction of the median nearest-neighbour
        distance of the training runs. Default 0.1.
    failure_penalty : bool
        Down-weight candidates likely to end badly: score x (1 - P(bad)).
        Default True.
    failure_model : {"auto", "knn", "classifier"}
        How P(bad) is estimated from every run's outcome: a run-level
        random-forest classifier once there are min_failures bad runs
        ("auto", default; nearest neighbours before that), always nearest
        neighbours ("knn"), or always the classifier.
    min_failures : int
        Bad runs (and good runs) needed before "auto" uses the classifier.
        Default 20.
    termination_column : str, optional
        A results column giving each run's termination category (one value
        per run). Default None: a run is a success if it has rows and is not
        listed as failed.
    termination_map : dict, optional
        Your categories -> "success" (a physical stopping condition was
        reached), "no_convergence" (retried with a jitter, then a failure)
        or "nonphysical" (an un-physical stopping condition: with
        nonphysical_class set, its rows are kept and labelled with that
        class, no outputs; otherwise it is recorded as a bad outcome and its
        rows are dropped; never retried). Default: the canonical names map to
        themselves. Unknown categories raise an error.
    cost_output : str, optional
        Regression output predicting runtime (for cost-aware scores).
    cost_gamma : float
        Cost exponent gamma in [0, 1]. Default 0 (off).
    noise : float or sequence
        Simulator noise variance in the transformed space. Default 0.
    xi : float
        EI/PI exploration margin. Default 0.
    quantile : float
        q for the observation-mode stopping test. Default 0.95.
    margin : float
        Pre-check margin m. Default 0.1.
    consecutive : int
        Rounds the pre-check must pass before the full check. Default 2.
    class_target : float
        Per-class recall and precision target. Default 0.99.
    class_test : {"point", "bound"}
        Point estimates (default) or Wilson lower bounds must reach the
        target.
    full_n_eff : float
        Effective samples for the full check. Default 2000.
    full_max_steps : int
        Longest full-check chain. Default 100000 (raised to chain_steps if
        smaller).
    seed_size : int, optional
        Seed runs per combination. Default max(1000, 10 x continuous
        simulator inputs).
    thinning : bool
        Thin tracks on ingest (optional). Default False: tracks are kept
        exactly as the simulator returns them.
    thin_step, input_scale, min_track_rows : thinning settings (see thinning.py):
        step 0.25, input scale 0.02 of each varying input's range in its own
        spacing, at least 10 rows per track.
    validity : callable, optional
        Optional physical-validity check: validity(rows DataFrame) -> bool
        array, True where a result row is physical. Rows it rejects are
        labelled ``nonphysical_class`` with their outputs removed, so that
        class gets no regressor, is not accepted, and the classifier learns
        where it lies. Default None (no check).
    nonphysical_class : str, optional
        The class label for rejected rows (must be one of the class
        output's categories); required with validity.
    max_retries : int
        Retries of a failed run with jittered inputs before it counts as a
        failure. Default 2.
    jitter : float
        Std of the jitter, as a fraction of each numeric simulator input's
        range in its own spacing (categories are never jittered). Default
        0.005.
    likelihood_schedule : None, "progress", "rounds" or callable, optional
        Exploration-to-exploitation schedule for the likelihood exponent s_L
        of the candidate chain (observation mode). None (default): s_L fixed
        at exponents["likelihood"]. "progress": s_L rises from
        schedule_start to that value as the regression shortfall d_r falls,
        s_L = start + (end - start) min(1, 1 / d_r). "rounds": linearly over
        schedule_rounds rounds. A callable is called as f(round, d_r) and
        returns s_L.
    schedule_start, schedule_rounds : float, int
        Start of the schedule (default 0, the prior) and its length for
        "rounds" (default 10).
    calibration_alpha : float
        Family-wise false-alarm rate of the calibration check (Bonferroni
        across all its tests). Default 0.05.
    full_retrain_every : int
        Full retrain every k rounds (warm otherwise). Default 5.
    max_rounds, max_runs, max_time : budget limits for run() (callable mode).
    oracle : callable, optional
        oracle(batch DataFrame) -> results DataFrame (callable mode).
    checkpoint_dir : str, optional
        Save the full state here after every round.
    run_prefix : str
        Prefix of the generated run IDs. Default "al".
    random_state : int, optional
    """

    def __init__(self, emulator, age=None, observations: Optional[Observations] = None,
                 thresholds: Optional[Thresholds] = None, accepted_classes=None, gate: str = "soft",
                 regression_heuristic: str = "alc", classification_heuristic: str = "bald", combine: str = "split",
                 p: Union[str, float] = 4.0, output_weights: Optional[dict] = None, weight_cap: float = 10.0,
                 class_priority: float = 2.0, alpha: Optional[float] = None, alpha_floor: float = 0.2,
                 alpha_cap: float = 0.9, exponents: Optional[dict] = None, sampler="stretch",
                 posterior_sampler: str = "stretch", n_walkers: Optional[int] = None, burn_in: int = 200,
                 chain_steps: int = 10000, walker_warm_start: bool = False, candidate_pool: int = 2000,
                 sobol_share: float = 0.25, gap_share: float = 0.05, n_references: int = 500,
                 n_samples: int = 600, batch_size: int = 100, selection: str = "greedy",
                 duplicate_fraction: float = 0.1, failure_penalty: bool = True, cost_output: Optional[str] = None,
                 cost_gamma: float = 0.0, noise=0.0, xi: float = 0.0, quantile: float = DEFAULT_QUANTILE,
                 margin: float = 0.1, consecutive: int = 2, class_target: float = 0.99, class_test: str = "point",
                 full_n_eff: float = 2000.0, full_max_steps: int = 100000, seed_size: Optional[int] = None,
                 thinning: bool = False, thin_step: float = DEFAULT_STEP, input_scale: float = DEFAULT_INPUT_SCALE,
                 min_track_rows: int = DEFAULT_MIN_ROWS, full_retrain_every: int = 5,
                 validity: Optional[Callable] = None, nonphysical_class: Optional[str] = None,
                 max_retries: int = 2, jitter: float = 0.005, likelihood_schedule=None,
                 schedule_start: float = 0.0, schedule_rounds: int = 10, calibration_alpha: float = 0.05,
                 failure_model: str = "auto", min_failures: int = 20, termination_column: Optional[str] = None,
                 termination_map: Optional[dict] = None,
                 max_rounds: Optional[int] = None, max_runs: Optional[int] = None, max_time: Optional[float] = None,
                 oracle: Optional[Callable] = None, checkpoint_dir: Optional[str] = None, run_prefix: str = "al",
                 random_state: Optional[int] = None):
        if emulator.run_id is None:
            raise ValueError("Active learning needs an emulator with a run-ID column (one simulator run per track).")
        if observations is None and thresholds is None:
            raise ValueError("Give observations (observation mode), thresholds (threshold mode), or both.")
        if int(chain_steps) < 1 or int(burn_in) < 0:
            raise ValueError("chain_steps must be >= 1 and burn_in >= 0.")
        full_max_steps = max(int(full_max_steps), int(chain_steps))
        if regression_heuristic not in sc.REGRESSION_HEURISTICS:
            raise ValueError(f"regression_heuristic must be one of {sc.REGRESSION_HEURISTICS}.")
        if classification_heuristic not in sc.CLASSIFICATION_HEURISTICS:
            raise ValueError(f"classification_heuristic must be one of {sc.CLASSIFICATION_HEURISTICS}.")
        if combine not in sc.COMBINERS:
            raise ValueError(f"combine must be one of {sc.COMBINERS}.")
        if regression_heuristic in ("ei", "pi") and observations is None:
            raise ValueError("EI and PI need a likelihood: they are not available in threshold mode.")
        if selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}.")
        if selection == "thompson" and observations is None:
            raise ValueError("Thompson sampling needs observations (it maximises each realisation's likelihood).")
        if not callable(sampler) and sampler not in SAMPLERS:
            raise ValueError(f"sampler must be one of {SAMPLERS} or a callable.")
        if posterior_sampler not in ("stretch", "pt", "smc"):
            raise ValueError("posterior_sampler must be 'stretch', 'pt' or 'smc'.")
        if gate not in ("soft", "hard"):
            raise ValueError("gate must be 'soft' or 'hard'.")
        if class_test not in ("point", "bound"):
            raise ValueError("class_test must be 'point' or 'bound'.")
        if class_priority < 1:
            raise ValueError("class_priority (lambda_c) must be >= 1.")
        if validity is not None:
            co = emulator.outputs.class_output
            if co is None or nonphysical_class not in tuple(co.categories):
                raise ValueError("validity needs a class output and nonphysical_class set to one of its categories.")
        if nonphysical_class is not None:
            co = emulator.outputs.class_output
            if co is None or nonphysical_class not in tuple(co.categories):
                raise ValueError("nonphysical_class must be one of the class output's categories.")
            if validity is None and termination_column is None:
                raise ValueError("nonphysical_class is used with a validity check or a termination_column.")
        canonical = ("success", "no_convergence", "nonphysical")
        if termination_map is not None:
            bad = sorted({v for v in termination_map.values() if v not in canonical}, key=str)
            if bad:
                raise ValueError(f"termination_map values must be {canonical} (got {bad}).")
        if termination_map is not None and termination_column is None:
            raise ValueError("termination_map needs a termination_column.")
        if int(max_retries) < 0 or not float(jitter) >= 0:
            raise ValueError("max_retries and jitter must be >= 0.")
        if likelihood_schedule is not None and not callable(likelihood_schedule) and \
                likelihood_schedule not in ("progress", "rounds"):
            raise ValueError("likelihood_schedule must be None, 'progress', 'rounds' or a callable.")
        if int(schedule_rounds) < 1:
            raise ValueError("schedule_rounds must be at least 1.")
        if not 0 < float(calibration_alpha) < 1:
            raise ValueError("calibration_alpha must be in (0, 1).")
        if not 0 <= cost_gamma <= 1:
            raise ValueError("cost_gamma must be in [0, 1].")
        if cost_output is not None and cost_output not in emulator.outputs.regression_names:
            raise ValueError(f"cost_output '{cost_output}' is not a regression output.")
        sc.check_power(p)

        self.emulator = emulator
        inputs = emulator.inputs
        if age is None:
            age = ("age",) if "age" in inputs else ()
        self.age = (age,) if isinstance(age, str) else tuple(age)
        for name in self.age:
            if name not in inputs:
                raise ValueError(f"age input '{name}' is not an emulator input.")
        self.simulator_inputs = inputs.without(*self.age) if self.age else inputs
        self.observations, self.thresholds = observations, thresholds
        names = emulator.outputs.regression_names
        for target in (observations, thresholds):
            if target is not None and tuple(target.names) != tuple(names):
                raise ValueError("observations/thresholds must cover the emulator's regression outputs, in order.")
        class_output = emulator.outputs.class_output
        self.classes = tuple(class_output.categories) if class_output else ()
        if accepted_classes is not None:
            unknown = [c for c in accepted_classes if c not in self.classes]
            if unknown:
                raise ValueError(f"Unknown accepted classes {unknown}.")
        self.accepted_classes = None if accepted_classes is None else tuple(accepted_classes)
        self.settings = dict(
            gate=gate, regression_heuristic=regression_heuristic, classification_heuristic=classification_heuristic,
            combine=combine, p=p, weight_cap=float(weight_cap), class_priority=float(class_priority),
            alpha=alpha, alpha_floor=float(alpha_floor), alpha_cap=float(alpha_cap),
            sampler=sampler if isinstance(sampler, str) else "callable", posterior_sampler=posterior_sampler,
            n_walkers=n_walkers, burn_in=int(burn_in), chain_steps=int(chain_steps),
            walker_warm_start=bool(walker_warm_start), candidate_pool=int(candidate_pool),
            sobol_share=float(sobol_share), gap_share=float(gap_share), n_references=int(n_references),
            n_samples=int(n_samples), batch_size=int(batch_size), selection=selection,
            duplicate_fraction=float(duplicate_fraction), failure_penalty=bool(failure_penalty),
            cost_output=cost_output, cost_gamma=float(cost_gamma), xi=float(xi), quantile=float(quantile),
            margin=float(margin), consecutive=int(consecutive), class_target=float(class_target),
            class_test=class_test, full_n_eff=float(full_n_eff), full_max_steps=int(full_max_steps),
            seed_size=seed_size, thinning=bool(thinning), thin_step=float(thin_step), input_scale=float(input_scale),
            min_track_rows=int(min_track_rows), full_retrain_every=int(full_retrain_every),
            max_rounds=max_rounds, max_runs=max_runs, max_time=max_time, run_prefix=run_prefix,
            nonphysical_class=nonphysical_class, max_retries=int(max_retries), jitter=float(jitter),
            likelihood_schedule=likelihood_schedule if (likelihood_schedule is None or
                                                        isinstance(likelihood_schedule, str)) else "callable",
            schedule_start=float(schedule_start), schedule_rounds=int(schedule_rounds),
            calibration_alpha=float(calibration_alpha), failure_model=failure_model,
            uses_validity=validity is not None,
            min_failures=int(min_failures), termination_column=termination_column,
            termination_map=None if termination_map is None else {str(k): v for k, v in termination_map.items()},
            random_state=random_state)
        self.output_weights = np.array([(output_weights or {}).get(n, 1.0) for n in names], float)
        e = {"prior": 1.0, "likelihood": 1.0, "classification": 1.0, "regression": 1.0}
        e.update(exponents or {})
        self.exponents = e
        self.noise = np.broadcast_to(np.asarray(noise, float), (len(names),)).copy()
        self.sampler = sampler
        self.oracle, self.checkpoint_dir = oracle, checkpoint_dir
        self.validity = validity
        self.failure_model = sel.FailureModel(failure_model, min_failures, min_failures, random_state)
        self.outcomes: dict = {}       # root run id -> {"unit": simulator inputs (encoded), "outcome": str}
        self.schedule = likelihood_schedule

        d = len(inputs)
        w = n_walkers or max(32, 4 * d)
        self.n_walkers = int(w + (w % 2))
        self.rng = np.random.default_rng(random_state)
        self.sobol = smp.SobolStream(d, seed=int(self.rng.integers(2 ** 31)))
        self.test_sobol = smp.SobolStream(len(self.simulator_inputs), seed=int(self.rng.integers(2 ** 31)))

        # state
        self.round = 0
        self.records: list = []
        self.pending = None            # the proposed batch (DataFrame) awaiting results
        self.failed_runs: dict = {}    # run id -> simulator inputs (unit box), for the failure penalty
        self.retry_queue: list = []    # failed runs to retry: {"root", "attempt", "values", "role"}
        self.run_origin: dict = {}     # retry run id -> [root run id, attempt]
        self.seen_classes: set = set()
        self.walkers = {"candidate": None, "posterior": None}
        self._last_references = None   # last round's reference points and their variances (realised-reduction check)
        self.precheck_passes = 0
        self.stopped, self.stop_reason = False, None
        self.last_full_retrain = -1
        self.last_statistics = None    # {"regression": (K,), "per_object": ..., "class": {...}}
        self.started = time.time()

    # ==================================================================
    # Basic pieces
    # ==================================================================

    @property
    def mode(self) -> str:
        if self.observations is not None and self.thresholds is not None:
            return "both"
        return "observation" if self.observations is not None else "threshold"

    @property
    def output_names(self) -> tuple:
        return tuple(self.emulator.outputs.regression_names)

    def _regressors_ready(self) -> bool:
        return any(c.fitted and c.regressors_fitted for c in self.emulator.components.values())

    def _to_values(self, unit):
        return self.emulator.inputs.from_unit(np.clip(unit, 0.0, 1.0))

    def _simulator_unit(self, values) -> np.ndarray:
        """Simulator-input coordinates (unit box, categories one-hot via encode) of full input values."""
        values = np.asarray(values, dtype=object if not self.emulator.inputs.is_numeric else float)
        cols = [self.emulator.inputs.index(n) for n in self.simulator_inputs.names]
        return self.simulator_inputs.encode(values[:, cols])

    # Methodology [NR-35] (discussed): non-accepted classes (no outputs: failed or non-physical) are excluded from
    #   the tolerances. See docs/necessary_reading.md.
    def accepted(self) -> Optional[tuple]:
        """
        The accepted classes: accepted_classes if given, else every class
        whose rows have output values (any class listed in a component's
        classes_without_outputs, and the non-physical class, are excluded).
        None without a class output.
        """
        if not self.classes:
            return None
        if self.accepted_classes is not None:
            names = list(self.accepted_classes)
        else:
            lacking = set()
            for component in self.emulator.components.values():
                lacking |= set(component.classes_without_outputs)
            names = [c for c in self.classes if c not in lacking]
        np_class = self.settings.get("nonphysical_class")
        return tuple(c for c in names if c != np_class)

    def _accepted_probability(self, probabilities) -> Optional[np.ndarray]:
        if probabilities is None or not self.classes:
            return None
        idx = [self.classes.index(c) for c in self.accepted()]
        return np.nansum(probabilities[:, idx], axis=1)

    def _accepted_route(self, route) -> np.ndarray:
        if not self.classes:
            return np.ones(len(route), dtype=bool)
        idx = [self.classes.index(c) for c in self.accepted()]
        return np.isin(route, idx)

    def _acceptance_weights(self, prediction) -> np.ndarray:
        """
        Weight of each point in the tolerances and the stopping test:
        P(accepted | theta) (gate "soft") or 1 / 0 by the predicted class
        (gate "hard"); 1 everywhere without a class output.
        """
        n = prediction.mean.shape[0]
        if not self.classes or prediction.probabilities is None:
            return np.ones(n)
        if self.settings["gate"] == "hard":
            route = getattr(prediction, "class_index", None)
            route = prediction.route if route is None else route   # an EnsembleView calls it route
            return self._accepted_route(route).astype(float)
        return np.nan_to_num(self._accepted_probability(prediction.probabilities))

    def _allowed_at(self, mean, objects=None) -> np.ndarray:
        """
        (n, K) allowed std at points: the strictest of f x sigma_obs (over the
        given objects, default all) and the threshold tolerance (stricter-of
        rule when both are given).
        """
        n, K = mean.shape
        out = np.full((n, K), np.inf)
        if self.observations is not None:
            allow = self.observations.allowed()
            sel_ = allow if objects is None else allow[np.atleast_1d(objects)]
            out = np.minimum(out, sel_.min(axis=0)[None, :])
        if self.thresholds is not None:
            out = np.minimum(out, self.thresholds.allowed(np.nan_to_num(mean)))
        return out

    @property
    def _coverage(self):
        return None if self.thresholds is None else self.thresholds.coverage

    # ==================================================================
    # Targets (log densities in the unit box)
    # ==================================================================

    def _predict(self, values, uncertainty=False, rng=None):
        return self.emulator.predict(values, return_std=True, return_covariance=self.observations is not None,
                                     class_uncertainty=uncertainty, distance=False, warn=False,
                                     n_samples=min(self.settings["n_samples"], 100), coverage=self._coverage,
                                     rng=rng)

    def _round_seed(self) -> int:
        """
        A seed fixed for the whole round (and not drawn from self.rng, so the
        run's other random draws are unchanged): the classifier's MC-dropout
        samples in the candidate chain use the same masks at every step, so
        the chain's target is a fixed function within the round.
        """
        base = self.settings.get("random_state")
        return int(np.random.SeedSequence([0 if base is None else int(base), int(self.round)]).generate_state(1)[0])

    def _log_prior(self, values):
        return np.asarray(self.emulator.inputs.log_prior(values), float)

    def _object_log_likelihood(self, prediction) -> np.ndarray:
        """(n, J) log-likelihood per object; -inf where the routed class is not accepted or has no regressor."""
        n = prediction.mean.shape[0]
        if prediction.covariance is None:
            return np.full((n, self.observations.n_objects), -np.inf)
        ll = self.observations.log_likelihood(prediction.mean, prediction.covariance)
        if prediction.class_index is not None:
            ok = self._accepted_route(prediction.class_index) & prediction.has_regressor
            ll[~ok] = -np.inf
        return ll

    def _posterior_parts(self, obj: int):
        """log_parts(unit) -> (log prior, log likelihood of object obj)."""
        def parts(unit):
            values = self._to_values(unit)
            lp = self._log_prior(values)
            pred = self._predict(values)
            return lp, self._object_log_likelihood(pred)[:, obj]
        return parts

    # Methodology [NR-23] (discussed): candidate chain uses a cheap point-wise score; ALC only on the final pool (a
    #   choice made for cost). See docs/necessary_reading.md.
    def _chain_score(self, prediction) -> np.ndarray:
        """
        Cheap point-wise acquisition for the candidate chain (normalised,
        target 1): the std ratio for regression, the chosen classification
        heuristic (BALD from the classifier's mutual information) for
        classification, combined as max (an OR, so the chain serves both
        parts of a split batch) or by the chosen combiner. The expensive
        heuristics (ALC, conditioning) are applied to the final candidate
        pool only: running them inside the chain would cost the reference
        set at every step.
        """
        n = prediction.mean.shape[0]
        reg = None
        if self._regressors_ready():
            allow = self._allowed_at(prediction.mean)
            reg = sc.power_mean(prediction.std / allow, self._weights(), self.settings["p"])
            reg = np.where(prediction.has_regressor, reg, np.nan)
        cls = None
        if self.classes and prediction.probabilities is not None:
            h = self.settings["classification_heuristic"]
            if h == "bald" and prediction.mutual_information is not None:
                raw = prediction.mutual_information
            else:
                raw = sc.classification_scores("least_confidence" if h == "bald" else h, prediction.probabilities)
            cls = raw / sc.classification_target(h, len(self.classes), self.settings["class_target"])
        if reg is None and cls is None:
            return np.ones(n)
        combine = self.settings["combine"]
        if combine in ("product", "sum"):
            out = sc.combine_scores(combine, cls, reg, self.settings["class_priority"],
                                    exponents=(self.exponents["classification"], self.exponents["regression"]))
            return np.exp(out) if combine == "product" else out
        parts = [np.nan_to_num(x) for x in (cls, reg) if x is not None]
        return np.maximum.reduce(parts)

    def _candidate_parts(self):
        """log_parts for the candidate chain: (s_p log prior, s_L log L + log a)."""
        e = self.exponents
        s_like = self.likelihood_exponent()
        seed = self._round_seed()

        def parts(unit):
            values = self._to_values(unit)
            lp = self._log_prior(values)
            pred = self._predict(values, uncertainty=self.settings["classification_heuristic"] == "bald", rng=seed)
            score = np.maximum(self._chain_score(pred), sc.SCORE_FLOOR)
            gate = self._accepted_probability(pred.probabilities)
            if gate is not None:
                if self.settings["gate"] == "hard":
                    gate = self._accepted_route(pred.class_index).astype(float)
                score = score * np.maximum(gate, sc.SCORE_FLOOR)
            like = np.log(score)
            if self.observations is not None and s_like != 0:
                ll = self._object_log_likelihood(pred)
                w = np.log(self.observations.weights / self.observations.weights.sum())
                mix = np.logaddexp.reduce(ll + w[None], axis=1)
                like = like + s_like * np.where(np.isfinite(mix), mix, -1e6)
            return e["prior"] * lp, like
        return parts

    # Methodology [NR-23] (discussed): exploration-to-exploitation schedule of the likelihood exponent. See
    #   docs/necessary_reading.md.
    def likelihood_exponent(self) -> float:
        """
        s_L for this round's candidate chain: fixed (no schedule), or rising
        from schedule_start towards exponents["likelihood"] with the
        schedule: low s_L spreads candidates over the prior (exploration),
        s_L = 1 follows the posterior (exploitation).
        """
        end = float(self.exponents["likelihood"])
        if self.schedule is None:
            return end
        start = self.settings["schedule_start"]
        d_r = self._regression_shortfall()
        if callable(self.schedule):
            return float(self.schedule(self.round, d_r))
        if self.schedule == "rounds":
            progress = min(1.0, self.round / self.settings["schedule_rounds"])
        else:
            progress = 0.0 if d_r is None else min(1.0, 1.0 / max(d_r, 1e-12))
        return start + (end - start) * progress

    # ==================================================================
    # Sampling
    # ==================================================================

    def _initial_walkers(self, key, n):
        if self.settings["walker_warm_start"] and self.walkers.get(key) is not None:
            w = np.asarray(self.walkers[key])
            if len(w) >= n:
                return w[:n].copy()
        x = self.rng.random((n, len(self.emulator.inputs)))
        return x

    def _run_chain(self, parts, key, n_steps, kind="stretch", burn=None, full=False):
        """Run a chain on log_parts; returns (unit samples (m, d), report)."""
        d = len(self.emulator.inputs)
        W = self.n_walkers
        burn = self.settings["burn_in"] if burn is None else burn
        rng = int(self.rng.integers(2 ** 31))
        if kind == "smc":
            out = smp.SMC(parts, lambda n: self.rng.random((n, d)), d, rng=rng).run(max(W * 8, 4 * d))
            return out["particles"], {"sampler": "smc", "stages": len(out["betas"]), "warnings": []}
        x0 = self._initial_walkers(key, W)
        if kind == "pt":
            result = smp.ParallelTempering(parts, d, rng=rng).run(x0, burn + n_steps)
        else:
            sampler = smp.StretchSampler(lambda u: (lambda a: a[0] + a[1])(parts(u)), d, rng=rng)
            result = sampler.run(x0, burn + n_steps)
        chain = result["chain"][burn:]
        self.walkers[key] = result["last"]
        report = smp.chain_report({**result, "chain": chain}, full=full)
        for message in report["warnings"]:
            _warn(f"{key} chain: {message}")
        return chain.reshape(-1, d), report

    def _thin_draw(self, samples, n):
        if len(samples) <= n:
            return samples
        return samples[self.rng.choice(len(samples), n, replace=False)]

    # Methodology [NR-23] (discussed): two targets: candidate chain vs posterior chain (no importance reweighting);
    #   multiple objects (NR-36). See docs/necessary_reading.md.
    def references(self, n=None, full=False):
        """
        Reference points for this round: approximate posterior samples of
        each object (observation mode; one chain per object), reference draws
        (threshold mode), or both. Returns (values, allowed (n, K) is computed
        later, object index per point (-1 for threshold draws), report).
        """
        n = self.settings["n_references"] if n is None else int(n)
        parts_values, owners, reports = [], [], []
        if self.observations is not None and self._regressors_ready():
            J = self.observations.n_objects
            per = max(1, n // J)
            for j in range(J):
                steps = self.settings["chain_steps"]
                if full:
                    unit, report = self._converged_chain(self._posterior_parts(j), f"posterior_{j}")
                else:
                    unit, report = self._run_chain(self._posterior_parts(j), "posterior", steps,
                                                   self.settings["posterior_sampler"])
                values = self._to_values(self._thin_draw(unit, per if not full else len(unit)))
                parts_values.append(values)
                owners.append(np.full(len(values), j))
                reports.append(report)
        if self.thresholds is not None or not parts_values:
            if self.thresholds is not None:
                values = self.thresholds.draw_reference(n if not full else 4 * n, self.emulator.inputs, self.rng)
            else:
                values = prior_draws(self.emulator.inputs, n, self.rng)
            parts_values.append(np.asarray(values))
            owners.append(np.full(len(values), -1))
        values = np.concatenate(parts_values) if len(parts_values) > 1 else parts_values[0]
        return values, np.concatenate(owners), reports

    # Methodology [NR-22] (discussed): full check: n_steps >= 50 tau, N_eff >= 2000. See docs/necessary_reading.md.
    def _converged_chain(self, parts, key):
        """
        Posterior chain for the full stopping check: run until n_steps >= 50
        tau and N_eff >= full_n_eff (or full_max_steps).
        """
        d = len(self.emulator.inputs)
        steps = self.settings["chain_steps"]
        report = {}
        while True:
            unit, report = self._run_chain(parts, key, steps, self.settings["posterior_sampler"],
                                           burn=self.settings["burn_in"], full=True)
            if report.get("long_enough") and report.get("n_eff", 0) >= self.settings["full_n_eff"]:
                break
            if steps >= self.settings["full_max_steps"]:
                _warn(f"{key}: the chain did not converge within full_max_steps={self.settings['full_max_steps']}.")
                report["converged"] = False
                break
            steps = min(2 * steps, self.settings["full_max_steps"])
        report.setdefault("converged", True)
        return unit, report

    def candidates(self, n=None, extra=None):
        """The candidate pool (values): chain samples, the Sobol share and any extra (user) candidates."""
        n = self.settings["candidate_pool"] if n is None else int(n)
        d = len(self.emulator.inputs)
        n_sobol = int(round(self.settings["sobol_share"] * n))
        n_chain = n - n_sobol
        pool, report = [], {}
        kind = self.sampler
        if callable(kind):
            parts = self._candidate_parts()
            pool.append(np.asarray(kind(lambda u: (lambda a: a[0] + a[1])(parts(u)), d, n_chain, self.rng)))
        elif kind in ("stretch", "pt", "smc"):
            steps = max(self.settings["chain_steps"], math.ceil(n_chain / self.n_walkers))
            unit, report = self._run_chain(self._candidate_parts(), "candidate", steps, kind)
            pool.append(self._thin_draw(unit, n_chain))
        elif kind == "sobol":
            pool.append(self.sobol.draw(n_chain))
        elif kind == "random":
            pool.append(smp.random_points(n_chain, d, self.rng))
        elif kind == "lhs":
            pool.append(smp.maximin_lhs(n_chain, d, self.rng))
        if n_sobol:
            pool.append(self.sobol.draw(n_sobol))
        values = self._to_values(np.concatenate(pool))
        if extra is not None:
            values = np.concatenate([values, np.asarray(extra, dtype=values.dtype)])
        return values, report

    # ==================================================================
    # The seed
    # ==================================================================

    # Methodology [NR-32] (discussed): Latin hypercube seed per combination, max(1000, 10 d). See
    #   docs/necessary_reading.md.
    def seed_batch(self):
        """
        The Latin hypercube seed: one maximin Latin hypercube per combination
        of the categorical simulator inputs, over the numeric simulator
        inputs, size max(1000, 10 x continuous simulator inputs) unless
        seed_size is set.
        """
        import itertools
        import pandas as pd
        sim = self.simulator_inputs
        numeric = [p for p in sim if not p.is_categorical]
        categorical = [p for p in sim if p.is_categorical]
        n_cont = sum(p.is_continuous for p in numeric)
        size = self.settings["seed_size"] or max(1000, 10 * n_cont)
        rows = []
        combos = list(itertools.product(*[p.categories for p in categorical])) if categorical else [()]
        for combo in combos:
            unit = smp.maximin_lhs(size, max(len(numeric), 1), self.rng)
            block = {}
            for j, p in enumerate(numeric):
                block[p.name] = np.asarray(p.from_unit(unit[:, j]))
            for p, v in zip(categorical, combo):
                block[p.name] = [v] * size
            rows.append(pd.DataFrame(block))
        frame = pd.concat(rows, ignore_index=True)[list(sim.names)]
        return self._label_batch(frame, roles=[None] * len(frame), reasons=["seed"] * len(frame))

    def _label_batch(self, frame, roles, reasons, ids=None):
        prefix = self.settings["run_prefix"]
        frame = frame.copy()
        frame[self.emulator.run_id] = ids if ids is not None else \
            [f"{prefix}{self.round}-{i}" for i in range(len(frame))]
        frame["_role"] = roles
        frame["_reason"] = reasons
        return frame.reset_index(drop=True)

    # ==================================================================
    # Scoring and the batch
    # ==================================================================

    def _weights(self) -> np.ndarray:
        shortfall = None if self.last_statistics is None else self.last_statistics.get("regression")
        if shortfall is None:
            return self.output_weights
        return sc.adaptive_output_weights(shortfall, self.output_weights, self.settings["weight_cap"])

    def _class_shortfall(self):
        if not self.classes:
            return None
        if self.last_statistics is None or self.last_statistics.get("class") is None:
            return 1e6  # untested: treat as failing
        return self.last_statistics["class"]["shortfall"]

    def _regression_shortfall(self):
        if self.last_statistics is None or self.last_statistics.get("regression") is None:
            return None
        return float(np.nanmax(self.last_statistics["regression"]))

    def propose_batch(self, candidates=None):
        """
        The next query batch: a DataFrame of simulator inputs with the run-ID
        column, "_role" ("test" for test runs chosen outside the acquisition,
        None otherwise) and "_reason" (what chose the run). Keep the run IDs:
        results must carry them. Also stored as ``pending``.
        """
        if self.stopped:
            raise RuntimeError(f"Active learning has stopped ({self.stop_reason}).")
        if self.pending is not None:
            raise RuntimeError("A batch is pending: ingest its results first.")
        import pandas as pd
        retries = self._retry_batch()
        if self.emulator.n_rows == 0:
            batch = self.seed_batch()
        else:
            batch = self._acquisition_batch(candidates, n_reserved=len(retries))
        if len(retries):
            batch = pd.concat([retries, batch], ignore_index=True)
        self.pending = batch
        return batch

    # Methodology [NR-26] (discussed): jitter retries before a failure counts. See docs/necessary_reading.md.
    def _jittered(self, sim_values):
        """Simulator inputs with Gaussian jitter (std ``jitter`` of each numeric input's unit range, own spacing)."""
        sim = self.simulator_inputs
        values = np.asarray(sim_values, dtype=object if not sim.is_numeric else float)[None]
        unit = np.atleast_2d(sim.to_unit(values))
        for j, p in enumerate(sim):
            if not p.is_categorical:
                unit[0, j] = np.clip(unit[0, j] + self.settings["jitter"] * self.rng.standard_normal(), 0.0, 1.0)
        return np.asarray(sim.from_unit(unit))[0]

    def _retry_batch(self):
        """The queued retries of failed runs, as batch rows (reason "retry", the original run's role)."""
        import pandas as pd
        if not self.retry_queue:
            return pd.DataFrame()
        sim = self.simulator_inputs
        rows = [self._jittered(item["values"]) for item in self.retry_queue]
        frame = pd.DataFrame({n: [r[j] for r in rows] for j, n in enumerate(sim.names)})
        for p in sim:
            if not p.is_categorical:
                frame[p.name] = frame[p.name].astype(float)
        ids = [f"{item['root']}~j{item['attempt']}" for item in self.retry_queue]
        for item, run in zip(self.retry_queue, ids):
            self.run_origin[run] = [item["root"], item["attempt"]]
        roles = [item["role"] for item in self.retry_queue]
        self.retry_queue = []
        return self._label_batch(frame, roles, ["retry"] * len(frame), ids)

    def _training_runs_unit(self):
        data = self.emulator._data
        if data is None or len(data) == 0:
            return np.zeros((0, self.simulator_inputs.num_features))
        first = data.groupby("_run", sort=False).head(1)
        values = self.emulator._input_values(first, self.emulator.inputs)
        return self._simulator_unit(values)

    def _test_runs_unit(self):
        data = self.emulator._data
        test = [k for k, v in self.emulator.runs.items() if v["role"] == "test"]
        if data is None or not test:
            return np.zeros((0, self.simulator_inputs.num_features))
        first = data[data["_run"].isin(test)].groupby("_run", sort=False).head(1)
        return self._simulator_unit(self.emulator._input_values(first, self.emulator.inputs))

    # Methodology [NR-33] (discussed): test runs chosen outside the acquisition: half gap-filling, half from the
    #   posterior/reference samples. See docs/necessary_reading.md.
    def _acquisition_batch(self, extra=None, n_reserved: int = 0):
        import pandas as pd
        s = self.settings
        n_batch = max(0, s["batch_size"] - int(n_reserved))
        t0 = time.time()
        ref_values, owners, ref_reports = self.references()
        t1 = time.time()
        cand_values, cand_report = self.candidates(extra=extra)
        t2 = time.time()
        n_c, n_r = len(cand_values), len(ref_values)
        all_values = np.concatenate([cand_values, np.asarray(ref_values, dtype=cand_values.dtype)])
        seed = int(self.rng.integers(2 ** 31))
        mixture = s["combine"] == "mixture"
        view = ensemble_view(self.emulator, all_values, s["n_samples"], seed, class_samples=bool(self.classes),
                             coverage=self._coverage, covariance=self.observations is not None, experts=mixture)
        cand_idx, ref_idx = np.arange(n_c), np.arange(n_c, n_c + n_r)

        # allowed std at the references (stricter-of) and at the candidates
        ref_mean = view.mean[ref_idx]
        ref_allow = np.full(ref_mean.shape, np.inf)
        for j in np.unique(owners):
            m = owners == j
            ref_allow[m] = self._allowed_at(ref_mean[m], None if j < 0 else [j]) if j >= 0 else \
                self._allowed_at(ref_mean[m])
        ref_ok = view.has_regressor[ref_idx] & np.all(np.isfinite(ref_allow), axis=1)
        ref_accept = self._acceptance_weights(view.take(ref_idx))
        ref_ok &= ref_accept > 0
        cand_allow = self._allowed_at(view.mean[cand_idx])
        weights = self._weights()
        ref_weights = np.ones(n_r)
        if self.observations is not None and self.observations.n_objects > 1:
            per_object = None if self.last_statistics is None else self.last_statistics.get("per_object")
            if per_object is not None:
                ow = sc.adaptive_output_weights(np.nanmax(np.asarray(per_object), axis=1), None, s["weight_cap"])
                ref_weights = np.where(owners >= 0, ow[np.maximum(owners, 0)], 1.0)
            ref_weights = ref_weights * np.where(owners >= 0, self.observations.weights[np.maximum(owners, 0)], 1.0)

        ref_weights = ref_weights * ref_accept
        # deviations used by ALC / conditioning (mixture realisations for "mixture")
        samples = mixture_samples(view, seed) if mixture else view.samples
        if mixture and samples is None:
            raise RuntimeError("The mixture combiner needs class-probability realisations and every class's "
                               "expert (a classifier with a spread of realisations, e.g. trees or an ensemble).")
        D = np.nan_to_num(samples - np.nanmean(samples, axis=0, keepdims=True))
        state = {"D": D, "P": view.probability_samples}

        # penalties and multipliers per candidate
        multiplier = np.ones(n_c)
        gate = self._accepted_probability(None if view.probabilities is None else view.probabilities[cand_idx])
        if gate is not None:
            if s["gate"] == "hard":
                gate = self._accepted_route(view.route[cand_idx]).astype(float)
            multiplier *= gate
        cand_sim = self._simulator_unit(cand_values)
        if s["failure_penalty"] and any(v["outcome"] in sel.BAD_OUTCOMES for v in self.outcomes.values()):
            multiplier *= 1.0 - self.failure_model.probability(cand_sim)
        cost = None
        if s["cost_output"] is not None and s["cost_gamma"] > 0:
            k = self.output_names.index(s["cost_output"])
            o = self.emulator.outputs.regression_outputs[k]
            cost = o.inverse_transform(view.mean[cand_idx, k])

        reg_ready = self._regressors_ready()
        K = len(self.output_names)

        def regression_score(remaining):
            if not reg_ready:
                return None
            h = s["regression_heuristic"]
            if h == "alc":
                if not ref_ok.any():
                    return None
                per = sc.alc_scores(state["D"], cand_idx, ref_idx[ref_ok], ref_allow[ref_ok], ref_weights[ref_ok],
                                    noise=0.0)
                per = per / 1.0  # normalised: a reduction equal to the allowed variance scores 1
                out = sc.power_mean(per, weights, s["p"])
            elif h in ("alm", "sigma"):
                var = (state["D"][:, cand_idx] ** 2).sum(axis=0) / max(state["D"].shape[0] - 1, 1)
                per = var / cand_allow ** 2 if h == "alm" else np.sqrt(var) / cand_allow
                out = sc.power_mean(per, weights, s["p"])
            else:
                ll = self.observations.log_likelihood_samples(samples[:, cand_idx])      # (S, n, J)
                best = self.observations.best_log_likelihood(self._truth_transformed())
                per = np.column_stack([sc.improvement_scores(ll[:, :, j], best[j], s["xi"], h)
                                       for j in range(ll.shape[2])])
                out = per @ (self.observations.weights / self.observations.weights.sum())
            return np.where(view.has_regressor[cand_idx], out, np.nan)

        def class_score(remaining):
            if not self.classes or view.probabilities is None:
                return None
            h = s["classification_heuristic"]
            P = state["P"]
            probs = view.probabilities[cand_idx] if P is None else np.nanmean(P[:, cand_idx], axis=0)
            raw = sc.classification_scores(h, probs, None if P is None else P[:, cand_idx])
            return raw / sc.classification_target(h, len(self.classes), s["class_target"])

        def finish(score):
            score = np.where(np.isfinite(score), score, 0.0) * multiplier
            return sel.cost_adjusted(score, cost, s["cost_gamma"])

        def on_pick(i):
            state["D"] = sel.condition(state["D"], int(cand_idx[i]), float(np.mean(self.noise)))
            if state["P"] is not None and s["classification_heuristic"] in ("bald", "least_confidence", "margin",
                                                                              "entropy", "softmax"):
                state["P"] = sel.condition_probabilities(state["P"], int(cand_idx[i]))

        # ---- test runs, chosen outside the acquisition
        existing_runs = len(self.emulator.runs)
        n_test_have = sum(v["role"] == "test" for v in self.emulator.runs.values())
        n_test = int(max(0, round(self.emulator.test_fraction * (existing_runs + n_batch)) - n_test_have))
        n_test = min(n_test, n_batch)
        train_unit = self._training_runs_unit()
        delta = sel.duplicate_tolerance(train_unit, s["duplicate_fraction"])
        filt = sel.DuplicateFilter(np.concatenate([train_unit, self._failed_unit()]), delta)
        rows, roles, reasons = [], [], []

        def accept_values(values, role, reason):
            u = self._simulator_unit(values[None])[0]
            if not filt.ok(u):
                return False
            filt.add(u)
            rows.append(values)
            roles.append(role)
            reasons.append(reason)
            return True

        n_gap = n_test // 2
        n_post = n_test - n_gap
        if n_gap:
            pool_unit = self.test_sobol.draw(max(8 * n_gap, 64))
            sim_values = self.simulator_inputs.from_unit(pool_unit)
            pool_enc = self.simulator_inputs.encode(sim_values)
            for i in smp.gap_filling(pool_enc, self._test_runs_unit(), 4 * n_gap):
                if sum(r == "test-gap" for r in reasons) >= n_gap:
                    break
                accept_values(self._full_from_simulator(sim_values[i]), "test", "test-gap")
        if n_post:
            order = self.rng.permutation(n_r)
            for i in order:
                if sum(r == "test-reference" for r in reasons) >= n_post:
                    break
                accept_values(np.asarray(ref_values)[i], "test", "test-reference")

        # ---- acquisition runs
        n_acq = n_batch - len(rows)
        n_gapfill = int(round(s["gap_share"] * n_acq))
        n_acq -= n_gapfill
        keys = list(range(n_c))

        def accept_candidate(i, reason):
            return accept_values(cand_values[i], None, reason)

        chosen_reasons = {}

        def accept_for(reason):
            def accept(i):
                ok = accept_candidate(i, reason)
                if ok:
                    chosen_reasons[i] = reason
                return ok
            return accept

        if s["selection"] == "thompson":
            ll = self.observations.log_likelihood_samples(samples[:, cand_idx])
            mix = np.logaddexp.reduce(ll + np.log(self.observations.weights / self.observations.weights.sum()),
                                      axis=2)
            sel.thompson_select(n_acq, mix, keys, accept_for("thompson"), self.rng)
        elif s["combine"] == "split" and reg_ready:
            alpha = sc.split_fraction(self._class_shortfall(), self._regression_shortfall(), s["class_priority"],
                                      s["alpha_floor"], s["alpha_cap"], s["alpha"], reg_ready)
            n_cls = int(round(alpha * n_acq))
            if n_cls and self.classes:
                sel.greedy_select(n_cls, lambda m: finish(class_score(m)), keys, accept_for("classification"), on_pick)
            sel.greedy_select(n_acq - sum(1 for r in reasons if r == "classification"),
                              lambda m: finish(regression_score(m)), keys, accept_for("regression"), on_pick)
        elif s["combine"] in ("product", "sum") or not reg_ready:
            def combined(m):
                c, r = class_score(m), regression_score(m)
                if c is None and r is None:
                    return np.ones(n_c)
                if s["combine"] == "product" and reg_ready:
                    return np.exp(sc.combine_scores("product", c, r, s["class_priority"],
                                                    exponents=(self.exponents["classification"],
                                                               self.exponents["regression"])))
                return sc.combine_scores("sum", c, r, s["class_priority"])
            sel.greedy_select(n_acq, lambda m: finish(combined(m)), keys,
                              accept_for("classification" if not reg_ready else s["combine"]), on_pick)
        else:  # mixture
            sel.greedy_select(n_acq, lambda m: finish(regression_score(m)), keys, accept_for("mixture"), on_pick)

        # ---- gap-filling share and top-up (e.g. if candidates ran out)
        short = n_batch - len(rows)
        if short > 0:
            pool_unit = self.test_sobol.draw(max(8 * short, 64))
            sim_values = self.simulator_inputs.from_unit(pool_unit)
            existing = np.concatenate([train_unit, np.array([self._simulator_unit(r[None])[0] for r in rows])
                                       if rows else np.zeros((0, train_unit.shape[1]))])
            for i in smp.gap_filling(self.simulator_inputs.encode(sim_values), existing, 4 * short):
                if len(rows) >= n_batch:
                    break
                accept_values(self._full_from_simulator(sim_values[i]), None, "gap")

        # predicted variance reduction at the references (for the realised-reduction check)
        var_before = (D[:, ref_idx] ** 2).sum(axis=0) / max(D.shape[0] - 1, 1)
        var_after = (state["D"][:, ref_idx] ** 2).sum(axis=0) / max(D.shape[0] - 1, 1)
        self._last_references = {"values": np.asarray(ref_values), "owners": owners,
                           "predicted_reduction": np.nanmean(var_before - var_after, axis=0),
                           "variance_before": np.nanmean(view.std[ref_idx] ** 2, axis=0)}
        self._proposal_report = {"chains": {"candidate": cand_report, "posterior": ref_reports},
                                 "timings": {"posterior_chains_s": t1 - t0, "candidate_chain_s": t2 - t1,
                                             "scoring_and_selection_s": time.time() - t2},
                                 "n_candidates": n_c, "n_references": n_r, "delta": delta,
                                 "alpha": None if s["combine"] != "split" else
                                 sc.split_fraction(self._class_shortfall(), self._regression_shortfall(),
                                                   s["class_priority"], s["alpha_floor"], s["alpha_cap"], s["alpha"],
                                                   reg_ready),
                                 "output_weights": np.asarray(weights).tolist(),
                                 "likelihood_exponent": self.likelihood_exponent()}
        values = np.array(rows, dtype=cand_values.dtype)
        cols = [self.emulator.inputs.index(n) for n in self.simulator_inputs.names]
        frame = pd.DataFrame({n: values[:, j] for n, j in zip(self.simulator_inputs.names, cols)})
        for p in self.simulator_inputs:
            if not p.is_categorical:
                frame[p.name] = frame[p.name].astype(float)
        return self._label_batch(frame, roles, reasons)

    def _full_from_simulator(self, sim_values):
        """Full input values from simulator inputs (age at its centre; it is dropped from the batch anyway)."""
        full = self.emulator.inputs.center().copy()
        for name, v in zip(self.simulator_inputs.names, np.atleast_1d(sim_values)):
            full[self.emulator.inputs.index(name)] = v
        return full

    def _failed_unit(self):
        if not self.failed_runs:
            return np.zeros((0, self.simulator_inputs.num_features))
        return np.array(list(self.failed_runs.values()))

    def _truth_transformed(self):
        data = self.emulator._data
        train = data["_run"].map(lambda r: self.emulator.runs[r]["role"] == "training").to_numpy()
        cols = []
        for o in self.emulator.outputs.regression_outputs:
            y = data[o.name].to_numpy(float)[train]
            with np.errstate(invalid="ignore", divide="ignore"):
                cols.append(np.where(y > 0, np.log10(np.where(y > 0, y, 1.0)), np.nan) if o.log_space else y)
        return np.column_stack(cols)

    # ==================================================================
    # Ingesting results
    # ==================================================================

    def ingest(self, results, failed: Sequence = ()) -> dict:
        """
        Add the simulator's results for the pending batch and advance the
        round: thin the tracks, record failures (``failed`` run IDs, plus any
        proposed run with no rows in results), add the data with the chosen
        roles, retrain (warm, full every full_retrain_every rounds), and run
        the stopping checks. Returns this round's record.
        """
        import pandas as pd
        if self.pending is None:
            raise RuntimeError("No batch is pending: call propose_batch first.")
        frame = results if isinstance(results, pd.DataFrame) else pd.DataFrame(results)
        rid = self.emulator.run_id
        if len(frame) == 0:  # every run failed: an empty table, possibly without columns
            frame = pd.DataFrame({c: pd.Series(dtype=object) for c in
                                  list(dict.fromkeys(list(frame.columns) + [rid]))})
        proposed = self.pending.set_index(rid)
        unknown = sorted(set(frame[rid]) - set(proposed.index), key=str)
        if unknown:
            raise ValueError(f"Results contain runs that were not proposed: {unknown[:5]}.")
        failed = set(failed) | (set(proposed.index) - set(frame[rid]))
        nonphysical_runs = set()
        if self.settings["termination_column"] is not None:
            col = self.settings["termination_column"]
            if col not in frame.columns:
                if len(frame):
                    raise ValueError(f"The results lack the termination column '{col}'.")
                frame[col] = pd.Series(dtype=object)
            mapping = self.settings["termination_map"]
            per_run = frame.groupby(rid, sort=False)[col].first()
            for run, label in per_run.items():
                outcome = str(label) if mapping is None else mapping.get(str(label))
                if outcome not in ("success", "no_convergence", "nonphysical"):
                    raise ValueError(f"Run {run!r}: unknown termination category {label!r}; add it to "
                                     "termination_map.")
                if outcome == "no_convergence":
                    failed.add(run)
                elif outcome == "nonphysical":
                    nonphysical_runs.add(run)
            frame = frame.drop(columns=[col])
        if nonphysical_runs and self.settings["nonphysical_class"] is None:
            failed_np = set(nonphysical_runs)      # recorded as a bad outcome, rows dropped, never retried
        else:
            failed_np = set()
        frame = frame[~frame[rid].isin(failed | failed_np)].copy()
        retried, given_up = [], []
        names = list(self.simulator_inputs.names)
        for run in sorted(failed_np, key=str):
            root, _ = self.run_origin.get(run, [run, 0])
            self._record_outcome(root, run, proposed, "nonphysical")
            self.failed_runs[root] = np.asarray(self.outcomes[root]["unit"])
            given_up.append(root)
        for run in sorted(failed - failed_np, key=str):
            root, attempt = self.run_origin.get(run, [run, 0])
            if attempt < self.settings["max_retries"]:
                original = self._root_values(root, run, proposed)
                role = proposed.loc[run, "_role"]
                self.retry_queue.append({"root": root, "attempt": attempt + 1, "values": list(original),
                                         "role": role if isinstance(role, str) else None})
                self._root_store[root] = list(original)
                retried.append(run)
            else:
                original = self._root_values(root, run, proposed)
                values = self._full_from_simulator(original)
                self.failed_runs[root] = self._simulator_unit(np.asarray(values)[None])[0]
                self._record_outcome(root, run, proposed, "no_convergence")
                given_up.append(root)
        for run in set(frame[rid]):
            root, attempt = self.run_origin.get(run, [run, 0])
            outcome = "nonphysical" if run in nonphysical_runs else ("fixed_by_retry" if attempt else "success")
            self._record_outcome(root, run, proposed, outcome)
        n_nonphysical = 0
        if nonphysical_runs and self.settings["nonphysical_class"] is not None and len(frame):
            bad = frame[rid].isin(nonphysical_runs).to_numpy()
            n_nonphysical += int(bad.sum())
            frame.loc[bad, self.emulator.outputs.class_output.name] = self.settings["nonphysical_class"]
            for name in self.output_names:
                frame[name] = frame[name].astype(float)
                frame.loc[bad, name] = np.nan
        if self.validity is not None and len(frame):
            ok = np.asarray(self.validity(frame), dtype=bool)
            if ok.shape != (len(frame),):
                raise ValueError("validity must return one boolean per result row.")
            bad = ~ok
            n_nonphysical += int(bad.sum())
            if n_nonphysical:
                frame.loc[bad, self.emulator.outputs.class_output.name] = self.settings["nonphysical_class"]
                for name in self.output_names:
                    frame[name] = frame[name].astype(float)
                    frame.loc[bad, name] = np.nan
        n_rows_raw = len(frame)
        if self.settings["thinning"] and len(frame) and self.age:
            frame = thin_frame(frame, rid, self.emulator.inputs.subset(list(self.age)), self.output_names,
                               self.emulator.outputs,
                               self.emulator.outputs.class_output.name if self.classes else None,
                               step=self.settings["thin_step"], scales=self._thinning_scales(),
                               input_scale=self.settings["input_scale"], min_rows=self.settings["min_track_rows"])
        new_classes = []
        if self.classes and len(frame):
            labels = set(frame[self.emulator.outputs.class_output.name].tolist())
            new_classes = sorted(labels - self.seen_classes, key=str) if self.seen_classes else []
            self.seen_classes |= labels
        roles = proposed.loc[frame[rid], "_role"].tolist() if len(frame) else []
        added = self.emulator.add_data(frame, roles=roles) if len(frame) else []

        # retrain: warm by default, full every full_retrain_every rounds
        full = self.round == 0 or (self.round - self.last_full_retrain) >= self.settings["full_retrain_every"]
        t_train = time.time()
        self._train(full)
        t_train = time.time() - t_train
        record = {"round": self.round, "n_proposed": len(proposed), "n_failed": len(failed),
                  "n_retried": len(retried), "n_given_up": len(given_up), "n_nonphysical_rows": n_nonphysical,
                  "n_nonphysical_runs": len(nonphysical_runs),
                  "rows_before_thinning": n_rows_raw, "rows_added": len(frame), "added": added,
                  "full_retrain": full, "new_classes": new_classes,
                  "reasons": proposed["_reason"].value_counts().to_dict(),
                  "proposal": getattr(self, "_proposal_report", None)}
        if new_classes:
            _warn(f"New class(es) {new_classes} appeared; the classifier counts as failing until they reach "
                  f"{self.settings['class_target']:.0%}.")
        t_checks = time.time()
        record.update(self._checks(new_classes))
        record["timings"] = {"training_s": t_train, "stopping_checks_s": time.time() - t_checks}
        record["failure_model"] = self._refit_failure_model()
        self.records.append(record)
        self.pending = None
        self.round += 1
        if self.checkpoint_dir:
            self.save(self.checkpoint_dir)
        return record

    def _record_outcome(self, root, run, proposed, outcome):
        """Record a run's outcome at its original simulator inputs, and refit the failure model."""
        original = self._root_values(root, run, proposed)
        values = self._full_from_simulator(original)
        self.outcomes[root] = {"unit": self._simulator_unit(np.asarray(values)[None])[0].tolist(),
                               "outcome": outcome}
        self._failure_model_stale = True

    def _refit_failure_model(self):
        if getattr(self, "_failure_model_stale", False) and self.outcomes:
            units = np.array([v["unit"] for v in self.outcomes.values()])
            labels = [v["outcome"] for v in self.outcomes.values()]
            self.failure_model.fit(units, labels)
        self._failure_model_stale = False
        return self.failure_model.report

    @property
    def _root_store(self) -> dict:
        if not hasattr(self, "_roots"):
            self._roots = {}
        return self._roots

    def _root_values(self, root, run, proposed):
        """The original simulator inputs of a run's root (jitter is always around the original point)."""
        if root in self._root_store:
            return self._root_store[root]
        return proposed.loc[run, list(self.simulator_inputs.names)].to_numpy()

    def _thinning_scales(self):
        """Output scales for thinning: the typical sigma_obs, or the tolerances."""
        if self.observations is not None:
            return np.median(self.observations.sigma, axis=0)
        return self.thresholds.tolerances

    # Methodology [NR-11] (discussed): warm starts with a full retrain every 5 rounds and before the final check. See
    #   docs/necessary_reading.md.
    def _train(self, full: bool):
        if full:
            self.emulator.train(warm_start=False, only_changed=False)
            self.last_full_retrain = self.round
        else:
            self.emulator.train(warm_start=True)

    # ==================================================================
    # Stopping
    # ==================================================================

    def _class_statistics(self, ref_values=None):
        """Per-class recall/precision on the test runs (and local accuracy at the references)."""
        if not self.classes:
            return None
        data = self.emulator._data
        test = data["_run"].map(lambda r: self.emulator.runs[r]["role"] == "test").to_numpy()
        if not test.any() or not self.emulator.components:
            return None
        rows = data[test]
        pred = self.emulator.predict(self.emulator._input_values(rows, self.emulator.inputs), return_std=False,
                                     distance=False, warn=False)
        if pred.class_index is None:
            return None
        truth = np.asarray(self.emulator.outputs.class_output.to_index(
            rows[self.emulator.outputs.class_output.name].to_numpy(dtype=object)), int)
        accepted = self.accepted()
        out = class_metrics(truth, pred.class_index, self.classes, rows["_run"].to_numpy(dtype=object), accepted,
                            self.settings["class_target"], self.settings["class_test"] == "bound")
        if ref_values is not None and len(ref_values):
            ref = self.emulator.predict(ref_values, return_std=False, distance=False, warn=False)
            if ref.probabilities is not None:
                out["local_accuracy"] = local_class_accuracy(ref.probabilities, ref.class_index, self.classes,
                                                             accepted)
                low = [k for k, v in out["local_accuracy"].items() if v < self.settings["class_target"]]
                out["local_passed"] = not low
                out["passed"] = out["passed"] and not low
        return out

    def _regression_statistics(self, ref_values, owners):
        pred = self.emulator.predict(ref_values, return_std=True, distance=False, warn=False,
                                     coverage=self._coverage)
        q = self.thresholds.quantile if self.thresholds is not None and self.observations is None \
            else self.settings["quantile"]
        overall = np.zeros(len(self.output_names))
        per_object = []
        w = self._acceptance_weights(pred)          # non-accepted classes are left out of the tolerances
        if self.observations is not None:
            for j in range(self.observations.n_objects):
                m = (owners == j) & (w > 0)
                if m.any():
                    stat = regression_statistic(pred.std[m], self._allowed_at(pred.mean[m], [j]), q, w[m])
                    per_object.append(stat)
                    overall = np.maximum(overall, stat)
        m = (owners < 0) & (w > 0)
        if m.any() and self.thresholds is not None:
            stat = regression_statistic(pred.std[m], self._allowed_at(pred.mean[m]), self.thresholds.quantile, w[m])
            overall = np.maximum(overall, stat)
        return overall, (np.array(per_object) if per_object else None), pred

    # Methodology [NR-30] (discussed): test-set coverage check with run-level (cluster-robust) standard errors and a
    #   Bonferroni correction; and boundary consistency. See docs/necessary_reading.md.
    def _calibration_check(self) -> dict:
        """
        Test-set coverage of every calibration, per combination, class with a
        regressor, output and calibration level c (0.683 or 0.95):

            coverage = fraction of test rows with |y - mu| <= z_c sigma_c

        (y the true value, mu the prediction, sigma_c the calibrated std, z_c
        = 1 or 1.96). Rows of one run are correlated, so its standard error
        is cluster-robust with runs as the independent units,

            SE^2 = G / (G - 1) * sum_g (k_g - p m_g)^2 / N^2,

        where p is the observed coverage, k_g and m_g the covered and total
        rows of run g, G the number of runs and N the number of rows. A test
        fails when p < c - z* SE, with z* the one-sided normal quantile at
        calibration_alpha / (number of tests) (Bonferroni), so the chance of
        any false alarm across all tests is at most calibration_alpha. Over-
        coverage (conservative error bars) never fails. Tests with fewer than
        2 runs are reported as insufficient.
        """
        from statistics import NormalDist
        from ..algorithms import ONE_SIGMA_COVERAGE
        em = self.emulator
        data = em._data
        is_test = data["_run"].map(lambda r: em.runs[r]["role"] == "test").to_numpy()
        tests = []
        for c, component in em.components.items():
            if not component.regressors_fitted:
                continue
            m_c = is_test & (data["_combination"] == c).to_numpy()
            if not m_c.any():
                continue
            rows = data[m_c]
            X = component._encode(em._input_values(rows, em.component_inputs))
            Y = rows[list(self.output_names)].to_numpy(float)
            T = component._truth_transformed(Y)
            runs = rows["_run"].to_numpy(dtype=object)
            if component.has_classifier:
                true = np.asarray(em.outputs.class_output.to_index(
                    rows[em.outputs.class_output.name].to_numpy(dtype=object)), int)
                groups = [(self.classes[i], key, true == i) for i, key in sorted(component.covered.items())]
            else:
                groups = [("all", None, np.ones(len(rows), dtype=bool))]
            for label, key, m in groups:
                if not m.any():
                    continue
                for cov in component._coverage_keys():
                    nominal = ONE_SIGMA_COVERAGE if cov is None else float(cov)
                    mean, std = component._transformed(key, X[m], cov)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        z = np.abs(T[m] - mean) / std
                    z_c = NormalDist().inv_cdf(0.5 + nominal / 2)
                    for k, name in enumerate(self.output_names):
                        ok = np.isfinite(z[:, k])
                        if not ok.any():
                            continue
                        covered = (z[ok, k] <= z_c).astype(float)
                        g = runs[m][ok]
                        _, inv = np.unique(g.astype(str), return_inverse=True)
                        G, N = int(inv.max()) + 1, covered.size
                        p = float(covered.mean())
                        if G >= 2:
                            k_g = np.bincount(inv, weights=covered, minlength=G)
                            m_g = np.bincount(inv, minlength=G)
                            se = math.sqrt(G / (G - 1) * float(np.sum((k_g - p * m_g) ** 2)) / N ** 2)
                        else:
                            se = float("nan")
                        tests.append({"combination": c, "class": label, "output": name, "coverage": nominal,
                                      "observed": p, "se": se, "n_rows": N, "n_runs": G})
        valid = [t for t in tests if np.isfinite(t["se"])]
        alpha = self.settings["calibration_alpha"]
        z_star = NormalDist().inv_cdf(1 - alpha / max(len(valid), 1))
        failures = [t for t in valid if t["observed"] < t["coverage"] - z_star * t["se"]]
        insufficient = [t for t in tests if not np.isfinite(t["se"])]
        consistency = []
        for c, component in em.components.items():
            report = component.test_report or {}
            if report.get("boundary_consistency", {}).get("consistent") is False:
                consistency.append(c)
        return {"passed": not failures and not consistency, "under_covered": failures, "checked": len(valid),
                "insufficient": insufficient, "z_threshold": z_star, "alpha": alpha,
                "inconsistent_boundaries": consistency}

    # Methodology [NR-28] (discussed): pre-check with margin 0.1 for 2 consecutive rounds, then the full check; new
    #   classes count as failing. See docs/necessary_reading.md.
    def _checks(self, new_classes) -> dict:
        """The stopping pre-check (and, when it has passed often enough, the full check)."""
        s = self.settings
        out = {}
        if not self._regressors_ready():
            cls = self._class_statistics()
            self.last_statistics = {"regression": None, "per_object": None, "class": cls}
            out["class"] = cls
            out["precheck"] = False
            self.precheck_passes = 0
            return out
        ref_values, owners, reports = self.references()
        reg, per_object, pred = self._regression_statistics(ref_values, owners)
        cls = self._class_statistics(ref_values)
        calibration = self._calibration_check()
        # realised vs predicted variance reduction at last round's references
        last = self._last_references
        if last is not None and len(last["values"]):
            after = self.emulator.predict(last["values"], return_std=True, distance=False, warn=False,
                                          coverage=self._coverage)
            out["variance_reduction"] = {
                "predicted": np.asarray(last["predicted_reduction"]).tolist(),
                "realised": (np.asarray(last["variance_before"]) - np.nanmean(after.std ** 2, axis=0)).tolist()}
        self.last_statistics = {"regression": reg, "per_object": None if per_object is None else per_object.tolist(),
                                "class": cls}
        class_ok = True if cls is None else bool(cls["passed"]) and not new_classes
        reg_ok = bool(np.all(reg <= 1.0 - s["margin"]))
        passed = reg_ok and class_ok and calibration["passed"]
        self.precheck_passes = self.precheck_passes + 1 if passed else 0
        out.update({"regression": reg.tolist(), "per_object": None if per_object is None else per_object.tolist(),
                    "class": cls, "calibration": calibration, "precheck": passed,
                    "precheck_passes": self.precheck_passes, "n_runs": len(self.emulator.runs),
                    "forecast": self._forecast(reg)})
        if self.precheck_passes >= s["consecutive"]:
            out["full_check"] = self.full_check()
        return out

    def _forecast(self, reg):
        history = [(r.get("n_runs"), np.nanmax(r["regression"])) for r in self.records if r.get("regression")]
        history.append((len(self.emulator.runs), float(np.nanmax(reg))))
        if len(history) < 3:
            return None
        n, q = zip(*history)
        return learning_curve_forecast(n, q, 1.0)

    def full_check(self) -> dict:
        """
        The full stopping check: full retrain (unless this round's was full),
        converged posterior chains (n_steps >= 50 tau, N_eff >= full_n_eff)
        or a large reference draw, then the regression statistic without the
        margin, the classification tests and the calibration check.
        """
        if self.last_full_retrain != self.round:
            self._train(True)
        ref_values, owners, reports = self.references(full=True)
        reg, per_object, _ = self._regression_statistics(ref_values, owners)
        cls = self._class_statistics(ref_values)
        calibration = self._calibration_check()
        converged = all(r.get("converged", True) for r in reports)
        passed = bool(np.all(reg <= 1.0)) and (cls is None or cls["passed"]) and calibration["passed"] and converged
        result = {"passed": passed, "regression": reg.tolist(), "class": cls, "calibration": calibration,
                  "chains": reports, "converged": converged}
        if passed:
            self.stopped, self.stop_reason = True, "converged: stopping test passed"
        else:
            self.precheck_passes = 0
        return result

    # ==================================================================
    # Callable mode
    # ==================================================================

    def _budget_reason(self):
        s = self.settings
        if s["max_rounds"] is not None and self.round >= s["max_rounds"]:
            return f"max_rounds={s['max_rounds']} reached"
        if s["max_runs"] is not None and len(self.emulator.runs) >= s["max_runs"]:
            return f"max_runs={s['max_runs']} reached"
        if s["max_time"] is not None and time.time() - self.started >= s["max_time"]:
            return f"max_time={s['max_time']} s reached"
        return None

    def run(self, oracle: Optional[Callable] = None) -> dict:
        """
        Callable mode: propose, simulate with oracle(batch) -> results (a
        table with the run-ID column; missing runs count as failed), ingest,
        until the stopping test passes or a budget limit is reached. Returns
        report().
        """
        oracle = oracle or self.oracle
        if oracle is None:
            raise ValueError("run() needs an oracle (or use propose_batch / ingest step by step).")
        while not self.stopped:
            reason = self._budget_reason()
            if reason:
                self.stopped, self.stop_reason = True, f"budget: {reason}"
                break
            batch = self.propose_batch()
            results = oracle(batch.drop(columns=["_role", "_reason"]))
            failed = ()
            if hasattr(results, "columns") and "failed" in results.columns:
                failed = results.loc[results["failed"].astype(bool), self.emulator.run_id].unique().tolist()
                results = results[~results["failed"].astype(bool)].drop(columns=["failed"])
            self.ingest(results, failed)
        return self.report()

    # ==================================================================
    # Reports and saving
    # ==================================================================

    def report(self) -> dict:
        return {"mode": self.mode, "round": self.round, "stopped": self.stopped, "stop_reason": self.stop_reason,
                "n_runs": len(self.emulator.runs), "n_failed": len(self.failed_runs),
                "budget_status": self._budget_reason(), "records": self.records, "settings": self.settings}

    def save(self, directory) -> str:
        """
        Save the full state: the emulator (emulator/), settings and records
        (state.json), walkers, failed runs and the pending batch. A callable
        oracle, sampler or reference distribution is not saved: pass it again
        to load.
        """
        directory = os.fspath(directory)
        os.makedirs(directory, exist_ok=True)
        self.emulator.save(os.path.join(directory, "emulator"))
        arrays = {}
        for key, w in self.walkers.items():
            if w is not None:
                arrays[f"walkers_{key}"] = np.asarray(w)
        if self.failed_runs:
            arrays["failed_keys"] = np.array(list(self.failed_runs.keys()), dtype=str)
            arrays["failed_unit"] = np.array(list(self.failed_runs.values()))
        np.savez(os.path.join(directory, "arrays.npz"), **arrays)
        if self.pending is not None:
            self.pending.to_csv(os.path.join(directory, "pending.csv"), index=False)
        elif os.path.exists(os.path.join(directory, "pending.csv")):
            os.remove(os.path.join(directory, "pending.csv"))
        obs = None
        if self.observations is not None:
            o = self.observations
            obs = {"values": o.values, "sigma": o.sigma, "weights": o.weights, "f": o.f}
        thr = None
        if self.thresholds is not None:
            t = self.thresholds
            thr = {"tolerances": dict(zip(t.names, t.tolerances.tolist())),
                   "relative": dict(zip(t.names, t.relative.tolist())),
                   "reference": t.reference if isinstance(t.reference, str) else
                   (np.asarray(t.reference).tolist() if not callable(t.reference) else "callable"),
                   "tolerance_coverage": t.tolerance_coverage, "quantile": t.quantile}
        state = {"version": STATE_VERSION, "settings": self.settings, "age": list(self.age),
                 "accepted_classes": None if self.accepted_classes is None else list(self.accepted_classes),
                 "output_weights": self.output_weights, "exponents": self.exponents, "noise": self.noise,
                 "n_walkers": self.n_walkers, "observations": obs, "thresholds": thr,
                 "round": self.round, "records": self.records, "seen_classes": sorted(self.seen_classes, key=str),
                 "retry_queue": self.retry_queue, "run_origin": self.run_origin, "roots": self._root_store,
                 "outcomes": self.outcomes,
                 "precheck_passes": self.precheck_passes, "stopped": self.stopped, "stop_reason": self.stop_reason,
                 "last_full_retrain": self.last_full_retrain,
                 "last_statistics": self.last_statistics, "rng": self.rng.bit_generator.state,
                 "sobol": self.sobol.state(), "test_sobol": self.test_sobol.state(),
                 "elapsed": time.time() - self.started}
        with open(os.path.join(directory, "state.json"), "w", encoding="utf-8") as f:
            json.dump(state, f, default=_json_default, indent=1)
        return directory

    @classmethod
    def load(cls, directory, oracle: Optional[Callable] = None, sampler=None, reference=None,
             validity: Optional[Callable] = None, likelihood_schedule=None) -> "ActiveLearning":
        """
        Resume from save() (only load directories you trust). Callables are
        not saved: pass the oracle, and the sampler, reference, validity or
        likelihood_schedule again if the saved run used them.
        """
        import pandas as pd
        from ..emulator import Emulator
        directory = os.fspath(directory)
        with open(os.path.join(directory, "state.json"), "r", encoding="utf-8") as f:
            state = json.load(f)
        if state.get("version") != STATE_VERSION:
            raise ValueError(f"Unsupported active-learning state version {state.get('version')!r}.")
        emulator = Emulator.load(os.path.join(directory, "emulator"))
        outputs = emulator.outputs
        obs = None
        if state["observations"] is not None:
            o = state["observations"]
            obs = Observations.__new__(Observations)
            obs.names = tuple(outputs.regression_names)
            obs.values, obs.sigma = np.asarray(o["values"]), np.asarray(o["sigma"])
            obs.n_objects = obs.values.shape[0]
            obs.weights, obs.f = np.asarray(o["weights"]), np.asarray(o["f"])
            obs.errors_in, obs.conversions = "transformed", {}
        thr = None
        if state["thresholds"] is not None:
            t = state["thresholds"]
            ref = t["reference"]
            if ref == "callable":
                if reference is None:
                    raise ValueError("The saved run used a callable reference distribution: pass reference=.")
                ref = reference
            elif not isinstance(ref, str):
                ref = np.asarray(ref, dtype=object if not emulator.inputs.is_numeric else float)
            thr = Thresholds(t["tolerances"], outputs, t["relative"], ref, t["tolerance_coverage"], t["quantile"])
        s = dict(state["settings"])
        if s["sampler"] == "callable":
            if sampler is None:
                raise ValueError("The saved run used a callable sampler: pass sampler=.")
            s["sampler"] = sampler
        keys = ("gate", "regression_heuristic", "classification_heuristic", "combine", "p", "weight_cap",
                "class_priority", "alpha", "alpha_floor", "alpha_cap", "sampler", "posterior_sampler", "n_walkers",
                "burn_in", "chain_steps", "walker_warm_start", "candidate_pool", "sobol_share", "gap_share",
                "n_references", "n_samples", "batch_size", "selection", "duplicate_fraction", "failure_penalty",
                "cost_output", "cost_gamma", "xi", "quantile", "margin", "consecutive", "class_target",
                "class_test", "full_n_eff", "full_max_steps", "seed_size", "thinning", "thin_step", "input_scale",
                "min_track_rows", "full_retrain_every", "max_rounds", "max_runs", "max_time", "run_prefix",
                "nonphysical_class", "max_retries", "jitter", "schedule_start", "schedule_rounds",
                "calibration_alpha", "failure_model", "min_failures", "termination_column", "termination_map",
                "random_state")
        schedule = s.get("likelihood_schedule")
        if schedule == "callable":
            if likelihood_schedule is None:
                raise ValueError("The saved run used a callable likelihood_schedule: pass likelihood_schedule=.")
            schedule = likelihood_schedule
        if s.get("uses_validity") and validity is None:
            raise ValueError("The saved run used a validity check: pass validity=.")
        al = cls(emulator, age=state["age"], observations=obs, thresholds=thr, validity=validity,
                 likelihood_schedule=schedule,
                 accepted_classes=state["accepted_classes"],
                 output_weights=dict(zip(outputs.regression_names, state["output_weights"])),
                 exponents=state["exponents"], noise=state["noise"], oracle=oracle,
                 checkpoint_dir=directory, **{k: s[k] for k in keys})
        al.n_walkers = state["n_walkers"]
        al.round, al.records = state["round"], state["records"]
        al.seen_classes = set(state["seen_classes"])
        al.retry_queue = state.get("retry_queue", [])
        al.run_origin = state.get("run_origin", {})
        al._roots = state.get("roots", {})
        al.outcomes = state.get("outcomes", {})
        al._failure_model_stale = True
        al._refit_failure_model()
        al.precheck_passes, al.stopped, al.stop_reason = state["precheck_passes"], state["stopped"], \
            state["stop_reason"]
        al.last_full_retrain = state["last_full_retrain"]
        ls = state["last_statistics"]
        if ls is not None and ls.get("regression") is not None:
            ls["regression"] = np.asarray(ls["regression"], float)
        al.last_statistics = ls
        al.rng.bit_generator.state = state["rng"]
        al.sobol = smp.SobolStream.from_state(state["sobol"])
        al.test_sobol = smp.SobolStream.from_state(state["test_sobol"])
        al.started = time.time() - state.get("elapsed", 0.0)
        arrays = np.load(os.path.join(directory, "arrays.npz"), allow_pickle=False)
        for key in ("candidate", "posterior"):
            if f"walkers_{key}" in arrays.files:
                al.walkers[key] = arrays[f"walkers_{key}"]
        if "failed_keys" in arrays.files:
            al.failed_runs = dict(zip(arrays["failed_keys"].tolist(), arrays["failed_unit"]))
        pending = os.path.join(directory, "pending.csv")
        if os.path.exists(pending):
            frame = pd.read_csv(pending)
            frame["_role"] = frame["_role"].where(frame["_role"].notna(), None)
            al.pending = frame
        return al
