# ALE — Active Learning Stage: Design

Status: agreed design, implemented 19 Nov 2026 (ale/active/, ale/cmd.py; see Section 14). Section 12 covers the population / CMD likelihood, which belongs to the inference stage; Section 13 covers threshold mode.

Notation used throughout:
- θ — a parameter vector in the emulator's input space (MESA inputs plus age).
- ℓ — index over emulated outputs (e.g. L, T_eff, R).
- k — index over classes; K — number of classes.
- s = 1…S — index over the S coherent emulator realisations (S = 30 ensemble members × 20 shared-mask dropout passes = 600 by default). A realisation is one fixed function applied to every point: one network (neural networks), one tree (random forests) or one pathwise posterior sample (Gaussian processes; see necessary reading NR-43).
- f_s(θ) — the value of realisation s at θ.
- μ(θ), σ_em(θ) — emulator predictive mean and calibrated standard deviation.
- σ_obs,ℓ — observational standard deviation of output ℓ.

---

## 1. The loop

One **round** (also "query batch") is:

1. Sample candidates (candidate chain) and, separately, approximate posterior samples (posterior chain).
2. Score candidates with the heuristics.
3. Build a query batch of n runs.
4. Send the batch to the oracle (MESA via the user's bridge).
5. Ingest results (including failed runs); retrain the emulator (warm or full).
6. Run the stopping pre-check; run the full check if triggered.

Rounds are seeded and reproducible. No retraining while runs are pending (pending-run conditioning is not implemented).

### 1.1 Oracle modes
- **Callable:** `oracle(batch) -> results`. For cheap simulators and toy problems.
- **Step-wise:** `propose_batch()` writes the batch; the user runs MESA; `ingest(results)` adds results and advances the round. Primary mode for MESA.

Results carry a failure flag. Failed runs are recorded as a class without outputs.

### 1.2 Cold start: Latin hypercube seed
- One maximin Latin hypercube **per combination** of categorical inputs.
- Over MESA inputs only (not age), built in the ParameterSet encoding (log spacing respected; discrete values snapped to their steps).
- Size per combination: max(1000, 10 × number of continuous MESA inputs).
- Option to begin from existing data instead.

### 1.3 Track thinning (optional; off by default since 19 Nov 2026, see Section 15)
A row is kept whenever the track has moved at least Δs since the last kept row:

Δs² = Σ_ℓ ((y_ℓ,i − y_ℓ,j) / s_ℓ)² + ((log t_i − log t_j) / s_t)²

- i — candidate row; j — last kept row.
- y_ℓ — output ℓ in the emulator's own spacing (e.g. log).
- s_ℓ — scale of output ℓ (default: the typical observational σ_ℓ).
- t — age; s_t — its scale.

Default Δs = 0.25 (in units of σ). Rows on either side of every class change are always kept; each track keeps a minimum number of rows. Can be switched off if the bridge already thins. Basis: distance-along-track resampling as in MIST (Dotter 2016).

### 1.4 Retraining
- Warm start by default; `full_retrain_every = 5` rounds; always a full retrain before the final stopping check.

### 1.5 Budget limits
- Maximum rounds, maximum total runs, optional wall-clock limit (callable mode). In step-wise mode these are reported only.

### 1.6 Checkpointing
After every round, save: the emulator, walker positions, Sobol state, round records, random-number-generator states, pending batch. Resume from any checkpoint. Follows the existing save/load pattern.

### 1.7 Test and validation runs per round
Chosen outside the acquisition: half by gap-filling (maximin), half drawn at random from the posterior samples. Fractions as set at cold start.

### 1.8 New classes
A class not seen before triggers a classifier retrain with the extra class; the class gets a regressor once it has `min_runs`; its appearance is recorded; the classifier counts as failing until the new class reaches the classification target.

---

## 2. Regression heuristics

### 2.1 ALC — default (Cohn, Ghahramani & Jordan 1996; cf. Leclercq 2018 ExpIntVar)
Expected variance reduction over M reference points θ_m (posterior samples):

a_ALC(θ̃) = (1/M) Σ_m Σ_ℓ ω_ℓ ΔV_ℓ(θ_m; θ̃) / σ²_obs,ℓ

ΔV_ℓ(θ_m; θ̃) ≈ Cov_s[f_s,ℓ(θ_m), f_s,ℓ(θ̃)]² / (Var_s[f_s,ℓ(θ̃)] + σ²_n)

- θ̃ — candidate; ω_ℓ — output weight (Section 4); σ²_n — simulator noise variance (≈ 0 for MESA).
- Cov_s, Var_s — sample covariance/variance over the S realisations (requires coherent realisations: shared dropout masks, trees or pathwise GP samples).
- Linear-Gaussian (ensemble-Kalman-style) approximation; reliable as a ranking, not as a forecast of post-retraining error.
- Diagnostic recorded each round: predicted vs realised variance reduction.

### 2.2 Alternatives
- **ALM** (MacKay 1992): σ²(θ̃).
- **σ ratio:** σ_mix/σ_obs.
- **EI / PI on the log-likelihood** (Jones, Schonlau & Welch 1998; Brochu, Cora & de Freitas 2010; Leclercq 2018): incumbent f* = best log-likelihood among simulated runs; computed from the realisations as E_s[max(0, log L_s − f* − ξ)] and P_s(log L_s > f* + ξ).

---

## 3. Classification heuristics

- **BALD** — default (Houlsby et al. 2011), on calibrated probabilities:
  I(θ) = H[p̄(θ)] − (1/S) Σ_s H[p_s(θ)], with p̄ = (1/S) Σ_s p_s and H[p] = −Σ_k p_k ln p_k.
- **Least confidence:** 1 − max_k p_k.
- **Margin** (Scheffer et al. 2001): 1 − (p₁ − p₂), p₁, p₂ the two largest probabilities.
- **Entropy:** H[p̄].
- **softmax** (kept from the original, as is): 1 − max of softmax(p). Documented as compressing the score range.
- `new_class` dropped.

---

## 4. Combining outputs (regression)

### 4.1 Normalisation by stopping target
ã_ℓ(θ) = a_ℓ(θ) / τ_ℓ, with τ_ℓ the score at target (for variance-type scores τ_ℓ = f_ℓ²). A score of 1 means "at target".

### 4.2 Weighted power mean (Hardy, Littlewood & Pólya 1934; weighted L_p-metric, Miettinen 1999)
ã(θ) = ( Σ_ℓ ω_ℓ ã_ℓ(θ)^p / Σ_ℓ ω_ℓ )^(1/p)

- `p = "sum"` — A-optimal (weighted mean; p = 1).
- `p = "max"` — limit form (max over outputs with ω_ℓ > 0; weights only exclude).
- `p` real ≥ 1; default 4. Values < 1 rejected.
- Computed as x_max · M_p(x / x_max) to avoid overflow.

### 4.3 Adaptive output weights
ω_ℓ = w_ℓ · min(Q̂_q,ℓ / f_ℓ, ω_max)

- Q̂_q,ℓ — previous round's q = 95% quantile of σ_em,ℓ/σ_obs,ℓ over posterior samples.
- w_ℓ — optional user weight (default 1); ω_max — cap (default 10).

---

## 5. Combining classification and regression

`combine` ∈ {"split" (default), "product", "sum", "mixture"}.

- **split:** fraction α of each batch chosen by classification, 1 − α by regression; duplicates removed across both parts.
- **product:** log a = s_c log a_c + s_r log a_r (needs no normalisation; small floor avoids −∞).
- **sum:** w_c ã_c + w_r ã_r on target-normalised scores.
- **mixture:** ALC on realisations of the class-marginalised prediction; uses
  Var_mix,ℓ = Σ_k p_k σ²_k,ℓ + Σ_k p_k (μ_k,ℓ − μ̄_ℓ)².
  Requires a spread of classifier realisations; raises a clear error otherwise.
- With `classifier=None` or one class, all four reduce to the regression score.

### 5.1 Classification target normalisation
- Least confidence: τ_c = 0.01.
- BALD: τ_c = H_b(0.01) + 0.01 ln(K − 1), with H_b(x) = −x ln x − (1−x) ln(1−x) (≈ 0.056 nats for K = 2). Used for normalisation only.

### 5.2 Adaptive α with classification priority
d_c = max_k e_k / 0.01, e_k = 1 − min(recall_k, precision_k)
d_r = max_ℓ Q̂_q,ℓ / f_ℓ
α = clip( λ_c d_c / (λ_c d_c + d_r), α_floor, α_max )

- Defaults: λ_c = 2, α_floor = 0.2, α_max = 0.9. A fixed α may be set instead.
- Before the regressor gate passes, α = 1.
- Other combiners: priority via w_c = λ_c (sum), s_c = λ_c s_r (product), between-class term × λ_c (mixture).

### 5.3 Gating
Soft by P(accepted | θ) by default; hard gate optional. Hard routing during active learning.

---

## 6. Candidate generation

All generators use the ParameterSet encoding (each parameter's own spacing; discrete values snapped).

- **Default:** built-in affine-invariant ensemble sampler, stretch move (Goodman & Weare 2010); walkers in 2-D rows; one batched forward pass per step.
- **PT-MCMC:** custom rebuild on the stretch move: temperature ladder, ensemble per temperature, adjacent swaps, optional adaptive ladder (Vousden, Farr & Mandel 2016); all temperatures in one forward pass.
- **SMC** (Del Moral, Doucet & Jasra 2006).
- **Scrambled Sobol**, continuing across rounds (state saved).
- **Random** — baseline.
- **Maximin Latin hypercube**; **gap-filling share** of each batch.
- **User-supplied** sampler or candidate pool.
- **Walker warm start** from the previous round: optional, off by default.

### 6.1 Two targets
- Candidate chain: π_acq(θ) ∝ p(θ)^{s_p} L(θ)^{s_L} a(θ).
- Posterior chain: π_post(θ) ∝ p(θ) L(θ), likelihood with covariance Σ_obs + Σ_em.
- Global mode (no observations): posterior draws directly from the prior.

---

## 7. Building the batch

- Greedy selection with conditioning on earlier picks: rank-one update for ALC; recomputed scores for others; approximate for BALD (exact: BatchBALD, Kirsch et al. 2019).
- Thompson sampling option (Hernández-Lobato et al. 2017).
- Merge candidates on the same track (differ only in age).
- Duplicate removal against existing and selected runs; adaptive tolerance δ = 0.1 × median nearest-neighbour distance among training runs (encoded unit box).
- Failure-prone candidates receive a soft penalty (failures learnt as a class).
- Cost-aware option: a / ĉ^γ (Snoek, Larochelle & Adams 2012); ĉ = predicted runtime (extra regression output); γ ∈ [0, 1]; off by default.

---

## 8. Observations and likelihood (point objects)

- K objects (default 1); the user chooses whether to pass all objects or a representative sample.
- Each object: value and standard deviation for every output (column pairs, e.g. {"L": "sigma_L"}).
- Outputs are independent: Σ_obs = diag(σ²_L, σ²_Teff, σ²_R).
- σ converted to the emulator's spacing to first order, e.g. σ_logL = σ_L / (L ln 10); recorded in the report.
- Regressors predict MESA outputs only, never the observational error.

Log-likelihood for one object:

log L(θ) = −½ rᵀ (Σ_obs + Σ_em(θ))⁻¹ r − ½ log det(2π (Σ_obs + Σ_em(θ)))

- r = y_obs − μ(θ); Σ_em = D R D (D diagonal calibrated σ_em; R output-error correlation).

Multiple objects: ALC references are the union of objects' posterior samples; per-object weights like the output weights; candidate target uses (Σ_k ω_k L_k)^{s_L}; stopping must pass for every object.

---

## 9. Convergence and stopping

### 9.1 Every round
Fixed burn-in (default 200 steps) and 10000 kept steps per chain by default (comparable in cost to retraining or one long MESA run; per-round timings recorded); warning-only checks (acceptance fraction, walker spread).

### 9.2 Regression stopping test
Every output ℓ: σ_em,ℓ / σ_obs,ℓ < f_ℓ at the q = 95% quantile over posterior samples. Default f_ℓ = 0.1 (0.01 optional).

### 9.3 Classification stopping test
For every accepted class k, on the independent test set:
- recall_k = n_kk / n_k· ≥ 0.99, precision_k = n_kk / n_·k ≥ 0.99.
- Overall accuracy ≥ 0.99 reported.
- Local: E_k = mean over posterior samples routed to k of p_k(θ) ≥ 0.99.
- Reports Wilson (1927) lower bounds with effective n counted by run; warning when too few test runs to confirm 99% (rule of three: ≈ 300 needed; Hanley & Lippman-Hand 1983).
- Option `"bound"`: lower bounds must reach 0.99.
- `min_class_accuracy` gate gains a per-class option (remains lenient; only gates regressor training).

### 9.4 Pre-check (triggers the full check)
- Statistic on approximate samples passes with margin m = 0.1 for 2 consecutive rounds.
- Test-set calibration coverage, classifier tests and boundary consistency also pass.

### 9.5 Full check
Posterior chain run until N_steps ≥ 50τ and N_eff ≈ 2000, split-R̂ checked (integrated autocorrelation time τ as in emcee; Foreman-Mackey et al. 2013).

N_eff ≈ N_walkers × N_steps / τ; quantile standard error ≈ √(q(1−q)/N_eff).

### 9.6 Forecast (report only)
Learning curve Q̂_q(N) ≈ A N^(−β) fitted to round history (Cortes et al. 1994; Hestness et al. 2017).

---

## 10. Records and comparisons

Per round: selected runs and which criterion/combiner chose each; test-set error; calibrated ratio; posterior-weighted σ²/σ²_obs; stopping statistics (regression and per class); ALC predicted vs realised reduction; timings; new classes; failures.

Later helper (with plotting module): loop over heuristics × combiners × seeds on toy oracles (e.g. ALM vs ALC).

---

## 11. Decisions log (summary)

| Item | Decision |
|---|---|
| Combiner default | split |
| α | adaptive, λ_c = 2, floor 0.2, cap 0.9; fixed optional |
| Classifier default | BALD; least confidence, margin, entropy, softmax kept |
| Regressor default | ALC; ALM, σ ratio, EI/PI options |
| p | default 4; "sum", "max", real ≥ 1 |
| f | 0.1 per output |
| Classifier target | 99% per-class recall and precision |
| PT-MCMC | custom rebuild |
| Duplicate tolerance | adaptive |
| Objects | K, default 1 |
| Seed | per-combination maximin LHS, max(1000, 10 d) |
| Thinning | on, Δs = 0.25 σ |
| Full retrain | every 5 rounds |
| Pending runs | not implemented |

---

## 12. Population / CMD likelihood (inference stage only)

Not used by active learning. Built behind the same likelihood interface as point objects, so no restructuring is needed.

### 12.1 Structure
- **Two parameter spaces.** Inference runs over population function parameters φ (e.g. IMF slope α; μ_Z, σ_Z of a Gaussian Z; a narrow Gaussian in age; μ_Y, σ_Y); the emulator and MESA stay in θ. A population layer maps φ to p(θ | φ) from user sample functions. φ is not yet decided.
- **Likelihood interface.** Each likelihood supplies (a) log-likelihood with emulator error, (b) reference points in θ with weights, (c) its stopping statistic. Implementations: point objects (Section 8), CMD (this section), hierarchical (later).
- **Magnitudes** come from MESA's `custom_colors` and are emulated directly as outputs, one per filter.
- **Distance and extinction are fixed**, applied as constants after emulation (or not at all if the observed CMD is corrected). They are not fitted.
- **Photometric errors and completeness** (from the user's artificial-star tests) are optional user inputs; with both off, the synthetic CMD is error-free.

### 12.2 Cell probabilities P_b(φ)
Voronoi cells (Cappellari & Copin 2003) are built once from the observed stars, so cell areas A_b differ between cells but do not depend on φ. P_b(φ) is the fraction of synthetic stars (within the fixed window) landing in cell b. Two paths, both implemented:
- **Reweighting (default).** Emulate one fixed sample θ_i ~ q(θ) once; precompute each star's cell probabilities A_ib = ∫_b K(x | x_i) dx (photometric error kernel K; many fixed error draws); per φ:
  P_b(φ) = Σ_i w_i(φ) c_i A_ib / Σ_i w_i(φ) c_i A_i,W, with w_i = p(θ_i | φ) / q(θ_i), completeness c_i, A_i,W = Σ_b A_ib.
  Monitor N_eff = (Σ w)² / Σ w²; warn when low.
- **Fresh draws.** Per φ, draw stars from p(θ | φ) with common random numbers, emulate, count. Needed for narrow populations (e.g. a narrow Gaussian in age), where reweighting runs out of effective samples. Fine-grid (cloud-in-cell) deposition available to keep the likelihood smooth.

### 12.3 Likelihoods (both implemented)
- **Multinomial (default):** log L(φ) = Σ_b n_b log P_b(φ) (constant terms, including Σ_b n_b log A_b, dropped). n_b = observed count in cell b; per-cell counts used even though Voronoi binning makes them roughly equal.
- **Poisson:** λ_b = Λ P_b(φ); log L = Σ_b [n_b log λ_b − λ_b − log n_b!]. Λ (expected total in window) free or tied to a population parameter. Identical to multinomial for φ when Λ is free.
- **Goodness of fit:** Poisson likelihood ratio −2 ln PLR = 2 Σ_b [λ_b − n_b + n_b ln(n_b / λ_b)] (Dolphin 2002), or its multinomial analogue; reported.
- **Contamination:** P_b ← (1 − ε) P_b + ε u_b, with u_b = A_b / A_W (uniform in the window; A_W window area) or a control-field distribution. ε fitted as a parameter (default; Hogg, Bovy & Lang 2010), set from a control field, or fixed (only for clean, membership-selected samples). The earlier 10⁻⁴ was a placeholder, withdrawn.
- **Emulator error** (decision deferred to the inference stage): marginalise over realisations, log (1/S) Σ_s exp(Σ_b n_b log P_b^(s)), or plug in the mean with an over-dispersed count model (Dirichlet-multinomial / negative binomial). Per-cell emulator spread σ_b = Std_s[P_b^(s)].
- **Finite synthetic samples:** monitored by N_eff; Barlow & Beeston (1993) if needed.
- **Classes:** hard routing, or class-marginalised deposition of weight p_k at expert k's position.

---

## 13. Threshold mode (active learning without observations)

Active learning runs in one of two modes:
- **Observation mode** (Sections 8–9): observed values set where accuracy is needed (the posterior); σ_obs × f sets how accurate.
- **Threshold mode:** no observations. The user gives a tolerance t_ℓ per output; stopping requires σ_em,ℓ(θ) < t_ℓ at the q-quantile over a reference distribution.

Details:
- **Reference distribution:** the ParameterSet prior (default; drawn directly, no MCMC), or user-supplied draws or a sampler (e.g. stars from p(θ | φ) over a range of plausible φ).
- **Tolerances:** absolute in the emulator's own spacing (default, e.g. magnitudes); relative ("1% of L") optional, converted automatically. Suggested choice for CMD work: t ≈ 0.1 × photometric σ per band.
- **Heuristics:** ALC uses reference draws as reference points; σ ratio becomes σ_em / t; ALM unchanged; EI/PI raise a clear error.
- **Candidate target:** π_acq ∝ p(θ)^{s_p} a(θ). No posterior chain; no full convergence check.
- **Stopping, pre-check, output weights:** use Q̂_q,ℓ / t_ℓ in place of Q̂_q,ℓ / f_ℓ. Classification targets unchanged.
- **Test runs:** half gap-filling, half from the reference distribution.
- **Thinning scale:** t_ℓ in place of σ_obs,ℓ.

---

## 14. Implementation notes

- Code: `ale/active/` (scores, view, samplers, selection, targets, thinning, loop) and `ale/cmd.py`; tests in `tests/test_active.py` and `tests/test_cmd.py`.
- Small decisions taken as proposed: tolerances required in threshold mode; stricter-of when both modes are given; q = 95% in threshold mode (settable up to 1); tolerances on the 1σ error by default (`tolerance_coverage` option).
- Emulator changes: `add_data(roles=...)` for test runs chosen outside the acquisition; component option `class_accuracy_metric` ("overall" or "per_class") for the gate; per-class precision in the test report.
- Deviations and assumptions to review are listed in `docs/necessary_reading.md`, Part 2 (failure penalty by nearest neighbours; cheap score inside the candidate chain; assumed thinning age scale; calibration-check criterion; and others).

---

## 15. Changes agreed after implementation (19 Nov 2026)

- **Accepted classes:** classes without outputs (failed or non-physical rows) are not accepted by default and are excluded from the tolerances and the stopping test (weights P(accepted | θ), or dropped with the hard gate). A class waiting for enough runs stays accepted.
- **Physical-validity check (optional):** `validity(rows) -> bool`; rejected rows become `nonphysical_class` with no outputs.
- **Jitter retries:** a failed run is retried up to `max_retries = 2` times around its original point (jitter std 0.005 of each numeric input's range, own spacing) before it counts as a failure. Retries take the first slots of the next batch and keep the original run's role.
- **Exploration-to-exploitation schedule:** `likelihood_schedule` ("progress", "rounds" or a function) for the candidate chain's likelihood exponent s_L, from `schedule_start` (default 0) to 1; off by default. The cheap chain score is kept.
- **Thinning:** distance in the outputs and in every input that varies along a track, each in its own spacing (unit-box coordinate), scale `input_scale = 0.02`. Replaces the fixed log-age scale.
- **Calibration check:** cluster-robust standard errors by run and a Bonferroni correction (`calibration_alpha = 0.05`).
- **Chains:** 10000 kept steps per round by default (burn-in 200); full check up to 100000. Per-round timings are recorded.
- **Thinning off by default** (`thinning = True` to use it).
- **Termination categories:** `termination_column` and `termination_map` map your categories to "success", "no_convergence" (retried, then a failure) or "nonphysical" (rows labelled `nonphysical_class` if set, else a bad outcome; never retried).
- **Failure classifier:** every run's outcome is recorded at its simulator inputs; a run-level random forest (balanced class weights) gives P(bad) once there are 20 bad and 20 good runs, nearest neighbours before that; candidates are scored × (1 − P(bad)). None of this changes the emulator's inputs.
