"""pytest suite for ale.active: scores, samplers, selection, targets, thinning and the loop (toy tracks)."""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from ale import Emulator, ModelSpec, Output, OutputSet, Parameter, ParameterSet
from ale.active import (ActiveLearning, Observations, ParallelTempering, SMC, SobolStream, StretchSampler,
                        Thresholds, autocorrelation_time, class_metrics, classification_scores,
                        classification_target, gap_filling, maximin_lhs, power_mean, split_fraction, thin_track,
                        wilson_interval)
from ale.active import scores as sc
from ale.active import selection as sel
from ale.active.targets import learning_curve_forecast, regression_statistic

pytestmark = pytest.mark.filterwarnings("ignore::ale.algorithms.EmulatorWarning")

INPUTS = ParameterSet([Parameter("mass", 0.5, 5.0, log_space=True), Parameter("age", 0.0, 1.0)])
OUTPUTS = OutputSet([Output("logL"), Output("R", log_space=True), Output("phase", categories=("MS", "RGB"))])
RF = ModelSpec("random_forest", options={"n_estimators": 30})


def oracle(batch, points=25, fail_above=None):
    """Toy tracks: main sequence then red giant branch, lifetime falling with mass."""
    rows = []
    for _, b in batch.iterrows():
        m = b["mass"]
        if fail_above is not None and m > fail_above:
            continue  # a failed run: no rows
        age = np.linspace(0.01, 0.99, points)
        tms = 0.6 * m ** -0.3
        phase = np.where(age < tms, "MS", "RGB")
        logL = 3.5 * np.log10(m) + np.where(phase == "RGB", 1 + 2 * (age - tms), 0.3 * age)
        R = m ** 0.8 * np.where(phase == "RGB", 2 + 6 * (age - tms), 1 + 0.3 * age)
        rows.append(pd.DataFrame({"mass": m, "age": age, "logL": logL, "R": R, "phase": phase, "run": b["run"]}))
    if not rows:  # every run in the batch failed
        return pd.DataFrame(columns=["mass", "age", "logL", "R", "phase", "run"])
    return pd.concat(rows, ignore_index=True)


def observations(n=1):
    return Observations(pd.DataFrame({"logL": [1.2, 0.6][:n], "sigma_logL": [0.05, 0.05][:n],
                                      "R": [2.5, 1.3][:n], "sigma_R": [0.2, 0.1][:n]}),
                        {"logL": "sigma_logL", "R": "sigma_R"}, OUTPUTS)


def make(mode="obs", **kw):
    em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=RF, classifier=RF, component_options={"min_runs": 5},
                  random_state=0)
    base = dict(n_walkers=16, burn_in=10, chain_steps=10, candidate_pool=200, n_references=80, n_samples=30,
                batch_size=12, seed_size=30, max_rounds=3, oracle=oracle, random_state=1, full_n_eff=100,
                full_max_steps=200)
    base.update(kw)
    if mode == "obs":
        return ActiveLearning(em, observations=observations(), **base)
    if mode == "thr":
        return ActiveLearning(em, thresholds=Thresholds({"logL": 0.02, "R": 0.01}, OUTPUTS), **base)
    return ActiveLearning(em, observations=observations(), thresholds=Thresholds({"logL": 0.02, "R": 0.01}, OUTPUTS),
                          **base)


# ======================================================================
# Scores
# ======================================================================

class TestPowerMean:
    def test_special_cases(self):
        x = np.array([[1.0, 2.0, 4.0]])
        assert power_mean(x, p="sum")[0] == pytest.approx(7 / 3)
        assert power_mean(x, p=1)[0] == pytest.approx(7 / 3)
        assert power_mean(x, p="max")[0] == 4.0
        assert power_mean(x, p=200)[0] == pytest.approx(4.0 * (1 / 3) ** (1 / 200), rel=1e-9)

    def test_weights_normalised_and_one_means_target(self):
        assert power_mean(np.ones((1, 3)), [1, 5, 9], p=4)[0] == pytest.approx(1.0)

    def test_no_overflow_at_large_p(self):
        assert np.isfinite(power_mean(np.array([[1e200, 1.0]]), p=50)[0])

    def test_increases_with_p(self):
        x = np.array([[0.5, 1.0, 3.0]])
        values = [power_mean(x, p=p)[0] for p in (1, 2, 4, 8)]
        assert values == sorted(values)

    @pytest.mark.parametrize("bad", [0.5, 0, -1, "mean", float("inf")])
    def test_rejects_orders_below_one(self, bad):
        with pytest.raises(ValueError):
            power_mean(np.ones((1, 2)), p=bad)

    def test_max_ignores_zero_weight(self):
        assert power_mean(np.array([[9.0, 1.0]]), [0, 1], p="max")[0] == 1.0


class TestClassification:
    def test_targets(self):
        assert classification_target("least_confidence", 2) == pytest.approx(0.01)
        assert classification_target("margin", 3) == pytest.approx(0.02)
        assert classification_target("bald", 2) == pytest.approx(0.056, abs=1e-3)
        assert classification_target("bald", 5) == pytest.approx(0.070, abs=1e-3)

    def test_bald_zero_when_realisations_agree(self):
        p = np.tile([[0.7, 0.3]], (10, 4, 1))
        assert np.allclose(classification_scores("bald", p.mean(0), p), 0.0)

    def test_bald_positive_when_they_disagree(self):
        p = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
        assert classification_scores("bald", p.mean(0), p)[0] == pytest.approx(math.log(2))

    def test_softmax_compresses(self):
        assert classification_scores("softmax", np.array([[1.0, 0.0]]))[0] == pytest.approx(0.2689, abs=1e-4)

    def test_margin(self):
        assert classification_scores("margin", np.array([[0.6, 0.3, 0.1]]))[0] == pytest.approx(0.7)


class TestSplitFraction:
    @pytest.mark.parametrize("dc,dr,alpha", [(3, 3, 0.667), (3, 1.2, 0.833), (0.5, 5, 0.2), (10, 1, 0.9)])
    def test_table(self, dc, dr, alpha):
        assert split_fraction(dc, dr) == pytest.approx(alpha, abs=1e-3)

    def test_before_regressors_and_fixed(self):
        assert split_fraction(2, None, regressors_ready=False) == 1.0
        assert split_fraction(2, 3, fixed=0.4) == 0.4
        assert split_fraction(None, 3) == 0.0


class TestALC:
    def test_matches_linear_gaussian_reduction(self):
        rng = np.random.default_rng(0)
        S = 4000
        f = rng.standard_normal(S)
        D = np.stack([f, 0.5 * f + 0.1 * rng.standard_normal(S)], axis=1)[:, :, None]  # (S, 2, 1)
        D = D - D.mean(axis=0)
        out = sc.alc_scores(D, np.array([0]), np.array([1]), np.ones((1, 1)))
        assert out[0, 0] == pytest.approx(0.25, rel=0.05)

    def test_condition_removes_variance(self):
        rng = np.random.default_rng(1)
        f = rng.standard_normal((500, 1, 1))
        D = np.concatenate([f, 0.8 * f + 0.6 * rng.standard_normal((500, 1, 1))], axis=1)
        D -= D.mean(axis=0)
        before = D.var(axis=0, ddof=1)[:, 0]
        cov = (D[:, 0, 0] * D[:, 1, 0]).sum() / 499
        after = sel.condition(D, 0).var(axis=0, ddof=1)[:, 0]
        assert after[0] == pytest.approx(0.0, abs=1e-12)
        assert after[1] == pytest.approx(before[1] - cov ** 2 / before[0], rel=1e-9)

    def test_condition_with_noise(self):
        rng = np.random.default_rng(2)
        D = rng.standard_normal((800, 2, 1))
        D[:, 1] = D[:, 0]
        D -= D.mean(axis=0)
        v = D[:, 0, 0].var(ddof=1)
        after = sel.condition(D, 0, noise=v).var(axis=0, ddof=1)[0, 0]
        assert after == pytest.approx(v - v * v / (2 * v), rel=1e-9)


# ======================================================================
# Samplers
# ======================================================================

class TestSamplers:
    def test_stretch_recovers_gaussian(self):
        mu, sd = np.array([0.3, 0.6]), np.array([0.05, 0.1])
        r = StretchSampler(lambda x: -0.5 * (((x - mu) / sd) ** 2).sum(1), 2, rng=0).run(
            np.random.default_rng(1).random((32, 2)), 2000)
        c = r["chain"][500:].reshape(-1, 2)
        assert np.allclose(c.mean(0), mu, atol=0.01)
        assert np.allclose(c.std(0), sd, rtol=0.1)
        assert 10 < autocorrelation_time(r["chain"][500:]).max() < 100

    def test_needs_enough_walkers(self):
        with pytest.raises(ValueError):
            StretchSampler(lambda x: np.zeros(len(x)), 3).run(np.random.random((4, 3)), 5)

    def _bimodal(self, x):
        a = -0.5 * (((x - 0.2) / 0.03) ** 2).sum(1)
        b = -0.5 * (((x - 0.8) / 0.03) ** 2).sum(1)
        return np.zeros(len(x)), np.logaddexp(a, b)

    def test_parallel_tempering_finds_both_modes(self):
        start = np.random.default_rng(2).random((5, 32, 2)) * 0.1 + 0.15  # all walkers start in one mode
        r = ParallelTempering(self._bimodal, 2, n_temps=5, rng=0).run(start, 1500)
        frac = (r["chain"][300:].reshape(-1, 2)[:, 0] > 0.5).mean()
        assert 0.3 < frac < 0.7
        assert np.all(r["swap_acceptance"] > 0.05)

    def test_smc_evidence_and_modes(self):
        out = SMC(self._bimodal, lambda n: np.random.default_rng(3).random((n, 2)), 2, rng=0).run(2000)
        assert 0.35 < (out["particles"][:, 0] > 0.5).mean() < 0.65
        assert out["log_evidence"] == pytest.approx(math.log(2 * 2 * math.pi * 0.03 ** 2), abs=0.15)

    def test_sobol_continues(self):
        s = SobolStream(3, seed=1)
        s.draw(8)
        state = s.state()
        assert np.allclose(s.draw(4), SobolStream.from_state(state).draw(4))

    def test_maximin_lhs_is_latin(self):
        x = maximin_lhs(50, 3, rng=0)
        for j in range(3):
            assert sorted((x[:, j] * 50).astype(int)) == list(range(50))

    def test_gap_filling_avoids_existing(self):
        cand = np.array([[0.0, 0.0], [0.1, 0.1], [1.0, 1.0]])
        assert gap_filling(cand, np.zeros((1, 2)), 1)[0] == 2


# ======================================================================
# Targets and selection
# ======================================================================

class TestTargets:
    def test_sigma_conversion_to_log(self):
        o = observations()
        assert o.sigma[0, 1] == pytest.approx(0.2 / (2.5 * math.log(10)))
        assert o.values[0, 1] == pytest.approx(math.log10(2.5))
        assert np.allclose(o.allowed(), 0.1 * o.sigma)

    def test_log_likelihood_gaussian(self):
        o = observations()
        mean = o.values.copy()
        cov = np.zeros((1, 2, 2))
        ll = o.log_likelihood(mean, cov)[0, 0]
        assert ll == pytest.approx(-0.5 * np.sum(np.log(2 * math.pi * o.sigma[0] ** 2)))

    def test_thresholds_required_and_relative(self):
        with pytest.raises(ValueError):
            Thresholds({"logL": 0.1}, OUTPUTS)
        t = Thresholds({"logL": 0.1, "R": 0.01}, OUTPUTS, relative={"R": True})
        allowed = t.allowed(np.array([[2.0, 0.0]]))
        assert allowed[0, 1] == pytest.approx(math.log10(1.01))
        t95 = Thresholds({"logL": 0.1, "R": 0.1}, OUTPUTS, tolerance_coverage=0.95)
        assert t95.allowed(np.zeros((1, 2)))[0, 0] == pytest.approx(0.1 / 1.959964, rel=1e-5)
        assert t95.coverage == 0.95 and t.coverage is None

    def test_regression_statistic(self):
        std = np.array([[0.05], [0.1], [0.2]])
        assert regression_statistic(std, np.full((3, 1), 0.1), 0.5)[0] == pytest.approx(1.0)

    def test_class_metrics_imbalance(self):
        true = np.array([0] * 95 + [1] * 5)
        pred = np.zeros(100, dtype=int)  # the small class is absorbed into the large one
        m = class_metrics(true, pred, ("MS", "RGB"))
        assert m["overall_accuracy"] == 0.95
        assert not m["passed"]
        assert m["recall"]["RGB"] == 0.0
        assert "RGB" in m["too_few_runs"]

    def test_wilson(self):
        lo, hi = wilson_interval(100, 100)
        assert lo == pytest.approx(0.963, abs=1e-3) and hi == 1.0

    def test_forecast(self):
        n = np.array([100, 200, 400, 800])
        out = learning_curve_forecast(n, 10 * (n / 100.0) ** -0.5, 1.0)
        assert out["beta"] == pytest.approx(0.5) and out["runs_needed"] == pytest.approx(10000, rel=1e-6)


class TestSelection:
    def test_duplicate_tolerance_adapts(self):
        coarse = np.linspace(0, 1, 11)[:, None]
        fine = np.linspace(0, 1, 101)[:, None]
        assert sel.duplicate_tolerance(fine) < sel.duplicate_tolerance(coarse)

    def test_greedy_conditioning_spreads_batch(self):
        # two identical high-variance candidates and one slightly lower, independent one
        rng = np.random.default_rng(0)
        f = rng.standard_normal((400, 1))
        g = 0.9 * rng.standard_normal((400, 1))
        D = np.stack([f, f, g], axis=1)  # (S, 3, 1)
        state = {"D": D - D.mean(axis=0)}

        def score(m):
            return state["D"].var(axis=0)[:, 0]

        def pick(i):
            state["D"] = sel.condition(state["D"], i)

        chosen = sel.greedy_select(2, score, range(3), lambda k: True, pick)
        assert set(chosen) == {0, 2} or set(chosen) == {1, 2}

    def test_failure_probability(self):
        runs = np.array([[0.1], [0.2], [0.9]])
        p = sel.failure_probability(np.array([[0.15], [0.95]]), runs, np.array([True, True, False]), k=2)
        assert p[0] > p[1]

    def test_cost(self):
        assert np.allclose(sel.cost_adjusted([4.0], [4.0], 0.5), [2.0])


class TestThinning:
    def test_keeps_class_changes_and_drops_redundant_rows(self):
        age = np.linspace(0.1, 1.0, 200)
        y = np.where(age < 0.5, 0.0, 10 * (age - 0.5))[:, None]
        cls = np.where(age < 0.5, "MS", "RGB")
        keep = thin_track(y, age[:, None], step=0.25, scales=[0.1], input_scale=0.5, classes=cls, min_rows=5)
        assert len(keep) < 200
        change = int(np.argmax(cls == "RGB"))
        assert change in keep and change - 1 in keep
        # dense where the output changes fast
        assert np.sum(age[keep] > 0.5) > np.sum(age[keep] < 0.5)


# ======================================================================
# The loop
# ======================================================================

class TestLoop:
    def test_observation_mode_runs_and_records(self):
        al = make("obs")
        rep = al.run()
        assert rep["stop_reason"].startswith("budget")
        assert len(rep["records"]) == 3
        first, later = rep["records"][0], rep["records"][1]
        assert first["reasons"] == {"seed": 30}
        assert later["reasons"].get("test-gap", 0) + later["reasons"].get("test-reference", 0) >= 1
        assert "variance_reduction" in rep["records"][2]
        assert rep["records"][2]["regression"] is not None
        assert set(rep["records"][2]["timings"]) == {"training_s", "stopping_checks_s"}
        assert "candidate_chain_s" in rep["records"][2]["proposal"]["timings"]

    def test_test_runs_keep_their_role(self):
        al = make("obs", max_rounds=2)
        al.run()
        tests = [k for k, v in al.emulator.runs.items() if v["role"] == "test" and v["batch"] == 1]
        assert tests  # the test runs chosen outside the acquisition

    @pytest.mark.parametrize("combine", ["split", "sum", "product", "mixture"])
    def test_combiners_threshold_mode(self, combine):
        al = make("thr", combine=combine, max_rounds=2)
        rep = al.run()
        assert sum(rep["records"][1]["reasons"].values()) == 12

    @pytest.mark.parametrize("sampler", ["pt", "smc", "sobol", "random", "lhs"])
    def test_samplers(self, sampler):
        al = make("thr", sampler=sampler, max_rounds=2)
        al.run()
        assert al.round == 2

    @pytest.mark.parametrize("heuristic", ["alm", "sigma", "ei", "pi"])
    def test_regression_heuristics(self, heuristic):
        al = make("obs", regression_heuristic=heuristic, max_rounds=2)
        al.run()
        assert al.round == 2

    @pytest.mark.parametrize("heuristic", ["least_confidence", "margin", "entropy", "softmax"])
    def test_classification_heuristics(self, heuristic):
        al = make("thr", classification_heuristic=heuristic, max_rounds=2)
        al.run()
        assert al.round == 2

    def test_thompson_and_both_modes(self):
        make("both", selection="thompson", max_rounds=2).run()

    def test_ei_and_thompson_need_observations(self):
        with pytest.raises(ValueError):
            make("thr", regression_heuristic="ei")
        with pytest.raises(ValueError):
            make("thr", selection="thompson")

    def test_two_objects(self):
        em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=RF, classifier=RF, component_options={"min_runs": 5},
                      random_state=0)
        al = ActiveLearning(em, observations=observations(2), n_walkers=16, burn_in=10, chain_steps=10,
                            candidate_pool=200, n_references=80, n_samples=30, batch_size=12, seed_size=30,
                            max_rounds=3, oracle=oracle, random_state=1)
        rep = al.run()
        assert len(rep["records"][2]["per_object"]) == 2

    def test_stepwise_failures_and_resume(self, tmp_path):
        al = make("thr", checkpoint_dir=str(tmp_path), oracle=None, max_retries=0)
        batch = al.propose_batch()
        al.ingest(oracle(batch))
        batch = al.propose_batch()
        results = oracle(batch, fail_above=3.0)
        record = al.ingest(results)
        assert record["n_failed"] == int((batch["mass"] > 3.0).sum())
        assert len(al.failed_runs) == record["n_failed"]
        pending = al.propose_batch()
        al.save(tmp_path)
        again = ActiveLearning.load(tmp_path)
        assert again.pending is not None and list(again.pending["run"]) == list(pending["run"])
        assert again.round == al.round and len(again.failed_runs) == len(al.failed_runs)
        again.ingest(oracle(again.pending.drop(columns=["_role", "_reason"])))
        assert again.round == al.round + 1

    def test_pending_blocks_new_batch(self):
        al = make("thr", oracle=None)
        al.propose_batch()
        with pytest.raises(RuntimeError):
            al.propose_batch()

    def test_full_check_can_stop(self):
        loose = Thresholds({"logL": 5.0, "R": 5.0}, OUTPUTS)
        em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=RF, classifier=RF,
                      component_options={"min_runs": 5}, random_state=0)
        al = ActiveLearning(em, thresholds=loose, n_walkers=16, burn_in=10, chain_steps=10, candidate_pool=200,
                            n_references=80, n_samples=30, batch_size=12, seed_size=60, max_rounds=8,
                            oracle=oracle, random_state=1, class_target=0.5)
        rep = al.run()
        full = [r["full_check"] for r in rep["records"] if "full_check" in r]
        assert full, "the full check never ran"
        assert rep["stopped"]


class TestOptions:
    def test_seed_per_combination(self):
        inputs = ParameterSet([Parameter("mass", 0.5, 5.0, log_space=True), Parameter("age", 0.0, 1.0),
                               Parameter("net", categories=["pp", "cno"])])
        outputs = OutputSet([Output("logL")])
        em = Emulator(inputs, outputs, split_by=["net"], run_id="run", regressor=RF, classifier=None)
        al = ActiveLearning(em, thresholds=Thresholds({"logL": 0.1}, outputs), seed_size=20, oracle=None)
        batch = al.seed_batch()
        assert batch.groupby("net").size().to_dict() == {"cno": 20, "pp": 20}
        assert "age" not in batch.columns

    def test_default_seed_size(self):
        em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=RF, classifier=RF)
        al = ActiveLearning(em, thresholds=Thresholds({"logL": 0.1, "R": 0.1}, OUTPUTS))
        assert len(al.seed_batch()) == 1000

    def test_cost_gate_warm_start_and_user_sampler(self):
        calls = []

        def user_sampler(log_target, n_dim, n, rng):
            calls.append(n)
            return rng.random((n, n_dim))

        al = make("thr", sampler=user_sampler, gate="hard", accepted_classes=["MS", "RGB"], cost_output="R",
                  cost_gamma=0.5, walker_warm_start=True, class_test="bound", max_rounds=2)
        al.run()
        assert calls and al.round == 2

    def test_extra_candidates(self):
        al = make("thr", oracle=None, sobol_share=0.0)
        al.ingest(oracle(al.propose_batch()))
        extra = np.array([[2.0, 0.5]])
        batch = al.propose_batch(candidates=extra)
        assert len(batch) == 12

    def test_invalid_settings(self):
        em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=RF, classifier=RF)
        thr = Thresholds({"logL": 0.1, "R": 0.1}, OUTPUTS)
        with pytest.raises(ValueError):
            ActiveLearning(em)
        with pytest.raises(ValueError):
            ActiveLearning(em, thresholds=thr, p=0.5)
        with pytest.raises(ValueError):
            ActiveLearning(em, thresholds=thr, class_priority=0.5)
        with pytest.raises(ValueError):
            ActiveLearning(Emulator(INPUTS, OUTPUTS, regressor=RF, classifier=RF), thresholds=thr)


class TestEmulatorRoles:
    def test_explicit_roles_and_top_up(self):
        em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=RF, classifier=RF, random_state=0)
        batch = pd.DataFrame({"mass": np.geomspace(0.6, 4.5, 40), "run": [f"r{i}" for i in range(40)]})
        data = oracle(batch, points=5)
        roles = np.where(data["run"].isin(["r0", "r1"]), "test", None)
        em.add_data(data, roles=roles)
        assert em.runs["r0"]["role"] == "test" and em.runs["r1"]["role"] == "test"
        counts = em.role_counts()[0]
        assert counts["test"] == round(0.15 * 40)  # topped up to the share
        with pytest.raises(ValueError):
            em.add_data(oracle(pd.DataFrame({"mass": [1.0], "run": ["x"]})), roles=["bogus"] * 25)

    def test_per_class_gate(self):
        from ale import EmulatorComponent
        c = EmulatorComponent(INPUTS, OUTPUTS, regressor=RF, classifier=RF, min_class_accuracy=0.9,
                              class_accuracy_metric="per_class", min_runs=2)
        result = {"accuracy": 0.95, "recall": {"MS": 1.0, "RGB": 0.5}, "precision": {"MS": 0.9, "RGB": 1.0}}
        assert c._gate_value(result) == 0.5
        with pytest.raises(ValueError):
            EmulatorComponent(INPUTS, OUTPUTS, regressor=RF, classifier=RF, class_accuracy_metric="worst")


def test_default_chain_length():
    em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=RF, classifier=RF)
    al = ActiveLearning(em, thresholds=Thresholds({"logL": 0.1, "R": 0.1}, OUTPUTS))
    assert al.settings["chain_steps"] == 10000 and al.settings["burn_in"] == 200
    assert al.settings["full_max_steps"] >= 10000
    with pytest.raises(ValueError):
        ActiveLearning(em, thresholds=Thresholds({"logL": 0.1, "R": 0.1}, OUTPUTS), chain_steps=0)



class TestNewOptions:
    def test_thinning_drops_rows_where_nothing_changes(self):
        age = np.linspace(0.0, 1.0, 500)[:, None]
        flat = np.zeros((500, 1))
        keep = thin_track(flat, age, step=0.25, scales=[1.0], input_scale=0.02, min_rows=5)
        assert 150 < len(keep) < 250   # set by the input term alone: range / (step * scale) = 200

    def test_validity_marks_nonphysical_rows(self):
        outputs = OutputSet([Output("logL"), Output("R", log_space=True),
                             Output("phase", categories=("MS", "RGB", "bad"))])
        em = Emulator(INPUTS, outputs, run_id="run", regressor=RF, classifier=RF, component_options={"min_runs": 5},
                      random_state=0)
        al = ActiveLearning(em, thresholds=Thresholds({"logL": 0.02, "R": 0.01}, outputs), n_walkers=16,
                            burn_in=5, chain_steps=5, candidate_pool=100, n_references=40, n_samples=30,
                            batch_size=10, seed_size=30, oracle=None, random_state=1,
                            validity=lambda f: f["logL"].to_numpy() < 2.0, nonphysical_class="bad")
        record = al.ingest(oracle(al.propose_batch()))
        assert record["n_nonphysical_rows"] > 0
        assert "bad" not in al.accepted()
        assert all("bad" in c.classes_without_outputs for c in al.emulator.components.values())
        with pytest.raises(ValueError):
            ActiveLearning(em, thresholds=Thresholds({"logL": 0.02, "R": 0.01}, outputs),
                           validity=lambda f: np.ones(len(f), bool))

    def test_jitter_retries_then_give_up(self):
        al = make("thr", oracle=None, max_retries=2, jitter=0.01)
        al.ingest(oracle(al.propose_batch()))
        batch = al.propose_batch()
        record = al.ingest(oracle(batch, fail_above=3.0))
        n_fail = int((batch["mass"] > 3.0).sum())
        assert record["n_retried"] == n_fail and not al.failed_runs
        retry = al.propose_batch()
        assert (retry["_reason"] == "retry").sum() == n_fail
        assert retry["run"].str.contains("~j1").sum() == n_fail
        assert len(retry) == 12  # retries count within the batch size
        al.ingest(oracle(retry, fail_above=3.0))
        again = al.propose_batch()
        al.ingest(oracle(again, fail_above=3.0))  # second retries fail too: given up
        assert len(al.failed_runs) >= n_fail

    def test_schedule(self):
        al = make("obs", oracle=None, likelihood_schedule="progress")
        assert al.likelihood_exponent() == 0.0
        al.last_statistics = {"regression": np.array([4.0, 2.0])}
        assert al.likelihood_exponent() == pytest.approx(0.25)
        al.last_statistics = {"regression": np.array([0.5, 0.2])}
        assert al.likelihood_exponent() == pytest.approx(1.0)
        r = make("obs", oracle=None, likelihood_schedule="rounds", schedule_rounds=4)
        r.round = 2
        assert r.likelihood_exponent() == pytest.approx(0.5)
        assert make("obs", oracle=None, likelihood_schedule=lambda k, d: 0.3).likelihood_exponent() == 0.3
        assert make("obs", oracle=None).likelihood_exponent() == 1.0

    def test_calibration_check_is_run_level_and_corrected(self):
        al = make("thr", max_rounds=2)
        al.run()
        check = al.records[-1]["calibration"]
        assert check["checked"] > 0 and check["z_threshold"] > 2.0
        assert all("n_runs" in t for t in check["under_covered"] + check["insufficient"])

    def test_non_accepted_excluded_from_statistic(self):
        al = make("thr", max_rounds=2, accepted_classes=["MS"], gate="hard")
        al.run()
        assert al.accepted() == ("MS",)
        assert al.records[-1]["regression"] is not None



class TestTerminations:
    def _oracle(self, batch):
        out = oracle(batch)
        m = out.groupby("run")["mass"].transform("first")
        out["term"] = np.where(m > 4.0, "unphysical_stop", np.where(m > 3.0, "no_conv", "max_age"))
        return out

    MAP = {"max_age": "success", "no_conv": "no_convergence", "unphysical_stop": "nonphysical"}

    def test_categories_and_failure_model(self):
        al = make("thr", oracle=None, termination_column="term", termination_map=self.MAP, max_retries=0,
                  failure_model="classifier", seed_size=60)
        rec = al.ingest(self._oracle(al.propose_batch()))
        outcomes = [v["outcome"] for v in al.outcomes.values()]
        assert "nonphysical" in outcomes and "no_convergence" in outcomes and "success" in outcomes
        assert rec["failure_model"]["model"] == "classifier"
        p = al.failure_model.probability(al._simulator_unit(np.array([[4.8, 0.5], [0.7, 0.5]])))
        assert p[0] > 0.5 > p[1]
        batch = al.propose_batch()
        assert (batch["mass"] > 3.0).mean() < 0.5   # penalised region gets fewer runs

    def test_nonphysical_rows_kept_as_class(self):
        outputs = OutputSet([Output("logL"), Output("R", log_space=True),
                             Output("phase", categories=("MS", "RGB", "bad"))])
        em = Emulator(INPUTS, outputs, run_id="run", regressor=RF, classifier=RF, component_options={"min_runs": 5},
                      random_state=0)
        al = ActiveLearning(em, thresholds=Thresholds({"logL": 0.02, "R": 0.01}, outputs), n_walkers=16,
                            burn_in=5, chain_steps=5, candidate_pool=100, n_references=40, n_samples=30,
                            batch_size=10, seed_size=30, oracle=None, random_state=1, termination_column="term",
                            termination_map=self.MAP, nonphysical_class="bad")
        rec = al.ingest(self._oracle(al.propose_batch()))
        assert rec["n_nonphysical_runs"] > 0 and rec["n_nonphysical_rows"] > 0
        assert "bad" not in al.accepted()

    def test_unknown_category_and_defaults(self):
        al = make("thr", oracle=None, termination_column="term")
        out = self._oracle(al.propose_batch())
        with pytest.raises(ValueError):
            al.ingest(out)
        assert make("thr", oracle=None).settings["thinning"] is False
        with pytest.raises(ValueError):
            make("thr", oracle=None, termination_map=self.MAP)



def test_ingest_accepts_empty_results():
    al = make("thr", oracle=None, max_retries=1)
    al.ingest(oracle(al.propose_batch()))
    batch = al.propose_batch()
    record = al.ingest(oracle(batch, fail_above=0.0))   # every run fails: no rows at all
    assert record["n_failed"] == len(batch) and record["rows_added"] == 0
    assert len(al.retry_queue) == len(batch)


def test_candidate_chain_score_fixed_within_round():
    # BALD with an MC-dropout network classifier: the chain's target at a point is the same on every call
    nn = ModelSpec("neural_network", n_members=2, options={"hidden": [16], "dropout": 0.2, "max_epochs": 20,
                                                           "device": "cpu"})
    em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=RF, classifier=nn, component_options={"min_runs": 5},
                  random_state=0)
    al = ActiveLearning(em, thresholds=Thresholds({"logL": 0.02, "R": 0.01}, OUTPUTS), n_walkers=16, burn_in=5,
                        chain_steps=5, candidate_pool=100, n_references=40, n_samples=30, batch_size=10,
                        seed_size=30, oracle=None, random_state=1)
    al.ingest(oracle(al.propose_batch()))
    parts = al._candidate_parts()
    unit = np.random.default_rng(0).random((8, 2))
    a, b = parts(unit), parts(unit)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
