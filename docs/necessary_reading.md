# Necessary reading

Companion to the ALE code (`ale/`) and the design doc (`docs/active_learning_design.md`), compiled 19 Nov 2026.

Updated 15 Dec 2026: fixes to random seeds and realisations (NR-10, NR-14, NR-23, NR-38), pathwise Gaussian-process realisations (NR-43), and Part 2 items 12–14.

Every place in the code where we discussed methodology carries a comment of the form

    # Methodology [NR-xx] (discussed): ... See docs/necessary_reading.md.

Part 1 lists each key: where it is in the code, what was discussed or decided, and the references. Part 2 lists the deviations and assumptions in the code that you should check. Part 3 is further recommended reading.

**Verification marks**
- **[verified]**: citation and link checked by web search during this session.
- **[memory]**: from my knowledge; not checked online in this session. Check these before citing.
- **[summary]**: the discussion took place in the earlier part of the chat, which survives only as a summary. The details may be incomplete.

---

## Part 1 — Necessary reading, by key

### NR-01 Emulator error in the likelihood (Σ_obs + Σ_em)
- **Code:** `targets.Observations.log_likelihood`, `component.class_predictions`, `emulator.class_predictions`.
- **Discussed:** The emulator's calibrated covariance Σ_em = D R D is added to the observational covariance in the Gaussian likelihood. Active learning uses hard routing; the final inference uses the class-marginalised likelihood. The likelihood was placed at the level above the emulator. [summary]
- **References:**
  - Kennedy, M. C. & O'Hagan, A. (2001). Bayesian calibration of computer models. *J. R. Stat. Soc. B* 63(3), 425–464. https://doi.org/10.1111/1467-9868.00294 [verified]
  - Higdon, D., Kennedy, M., Cavendish, J. C., Cafeo, J. A. & Ryne, R. D. (2004). Combining field data and computer simulations for calibration and prediction. *SIAM J. Sci. Comput.* 26(2), 448–466. https://doi.org/10.1137/S1064827503426693 [memory]

### NR-02 Correlation between output errors (D R D, shrinkage, positive-definite repair, test-set check)
- **Code:** `uncertainty.correlation_estimate`, `nearest_correlation`, `OutputCorrelation`, `compare_correlations`.
- **Discussed:**
  - The correlation is of standardised errors, measured about zero.
  - It is shrunk towards the identity (Schäfer–Strimmer), with cluster-robust standard errors by run, and repaired to the nearest positive-definite matrix.
  - Σ_em = D R D.
  - I had first called the D R D recipe "standard", which overstated it; this was corrected. [summary]
- **References:**
  - Conti, S. & O'Hagan, A. (2010). Bayesian emulation of complex multi-output and dynamic computer models. *J. Stat. Plan. Inference* 140(3), 640–651. https://doi.org/10.1016/j.jspi.2009.08.006 [memory]
  - Barnard, J., McCulloch, R. & Meng, X.-L. (2000). Modeling covariance matrices in terms of standard deviations and correlations, with application to shrinkage. *Statistica Sinica* 10, 1281–1311. https://www3.stat.sinica.edu.tw/statistica/j10n4/j10n416/j10n416.htm [memory]
  - Schäfer, J. & Strimmer, K. (2005). A shrinkage approach to large-scale covariance matrix estimation and implications for functional genomics. *Stat. Appl. Genet. Mol. Biol.* 4(1), Art. 32. https://doi.org/10.2202/1544-6115.1175 [memory]
  - Higham, N. J. (2002). Computing the nearest correlation matrix—a problem from finance. *IMA J. Numer. Anal.* 22(3), 329–343. https://doi.org/10.1093/imanum/22.3.329 [memory]
  - Cameron, A. C. & Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. *J. Human Resources* 50(2), 317–372. https://doi.org/10.3368/jhr.50.2.317 [memory]

### NR-03 Calibrating the regression std (quantile, the default, or rms)
- **Code:** `algorithms.base.Calibration`.
- **Discussed:** One factor per output. The quantile calibration (default) matches coverages (0.683, 0.95). The "rms" option is kept; the Student-t calibration was declined. [summary]
- **References:**
  - Kuleshov, V., Fenner, N. & Ermon, S. (2018). Accurate uncertainties for deep learning using calibrated regression. *ICML*. https://arxiv.org/abs/1807.00263 [memory]
  - Levi, D., Gispan, L., Giladi, N. & Fetaya, E. (2022). Evaluating and calibrating uncertainty prediction in regression tasks. *Sensors* 22(15), 5540. https://doi.org/10.3390/s22155540 [memory]

### NR-04 Validation split into early-stopping and calibration halves
- **Code:** `component._calibration_half`.
- **Discussed:** A stable sha256 hash of each run ID assigns validation runs to halves once a class has at least 20 runs. Calibration then happens on data that was not used for early stopping. [summary]
- **References:**
  - Prechelt, L. (1998). Early stopping — but when? In *Neural Networks: Tricks of the Trade*, LNCS 1524, 55–69. https://doi.org/10.1007/3-540-49430-8_3 [memory]
  - Guo et al. (2017), NR-07: calibration fitted on held-out data.

### NR-05 Run roles: independent test set, validation, cumulative fractions
- **Code:** `emulator._assign_roles`.
- **Discussed:**
  - Test runs at a cold start are k-means representatives (k = number of test runs).
  - Later test runs fill gaps (maximin); validation runs are drawn at random.
  - Cumulative fraction targets keep the shares from drifting, and the test and validation sets grow by the same fractions. [summary]
- **References:**
  - Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Trans. Inf. Theory* 28(2), 129–137. https://doi.org/10.1109/TIT.1982.1056489 [memory]
  - Johnson, M. E., Moore, L. M. & Ylvisaker, D. (1990). Minimax and maximin distance designs. *J. Stat. Plan. Inference* 26(2), 131–148. https://doi.org/10.1016/0378-3758(90)90122-B [memory]

### NR-06 Classifier gate and imbalanced classes
- **Code:** `component._gate_value`; option `class_accuracy_metric`.
- **Discussed:** `min_class_accuracy` gates regressor training. A per-class option (the worst class's min(recall, precision)) was added because overall accuracy can hide a small class. The gate stays lenient; the 99% requirement belongs to stopping (NR-29).
- **References:**
  - Brodersen, K. H., Ong, C. S., Stephan, K. E. & Buhmann, J. M. (2010). The balanced accuracy and its posterior distribution. *ICPR*, 3121–3124. https://doi.org/10.1109/ICPR.2010.764 [memory]

### NR-07 Calibrating class probabilities; expected calibration error
- **Code:** `algorithms.base.TemperatureScaling`, `ProbabilityCalibration`; `component.classifier_calibration`.
- **Discussed:**
  - `probability_calibration` is None (default), "temperature" (neural networks only, off by default; I had added it without your request, which I acknowledged), "platt" or "isotonic".
  - It is fitted on "all" rows or "boundary" rows (window 2).
  - The calibration check is the ECE, overall and near boundaries. [summary]
- **References:**
  - Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*. https://arxiv.org/abs/1706.04599 [memory]
  - Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, MIT Press, 61–74. (No DOI.) [memory]
  - Zadrozny, B. & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *KDD*, 694–699. https://doi.org/10.1145/775047.775151 [memory]
  - Naeini, M. P., Cooper, G. F. & Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. *AAAI*, 2901–2907. https://ojs.aaai.org/index.php/AAAI/article/view/9602 [memory]

### NR-08 Mixture of experts and routing
- **Code:** `component.EmulatorComponent`; `active.view.ensemble_view`.
- **Discussed:**
  - A classifier per combination, with regressor sets per class (or `single_regressor_set`, or `classifier=None`).
  - Routing is hard during active learning; the final inference marginalises over classes.
  - For a random forest a mixture of experts is likely unnecessary, but the uncertainty scheme works with it.
  - The Marcy–Storlie approach (binary classification, admissible set) extends to multiple classes. [summary]
- **References:**
  - Jacobs, R. A., Jordan, M. I., Nowlan, S. J. & Hinton, G. E. (1991). Adaptive mixtures of local experts. *Neural Computation* 3(1), 79–87. https://doi.org/10.1162/neco.1991.3.1.79 [memory]
  - Jordan, M. I. & Jacobs, R. A. (1994). Hierarchical mixtures of experts and the EM algorithm. *Neural Computation* 6(2), 181–214. https://doi.org/10.1162/neco.1994.6.2.181 [memory]
  - Gramacy, R. B. & Lee, H. K. H. (2008). Bayesian treed Gaussian process models with an application to computer modeling. *JASA* 103(483), 1119–1130. https://doi.org/10.1198/016214508000000689 [memory]
  - Marcy, P. W. & Storlie, C. B. (2020). Bayesian calibration of computer models with informative failures. arXiv:2006.07546. https://arxiv.org/abs/2006.07546 [verified]

### NR-09 Boundary diagnostics
- **Code:** `component.boundary_crossings`, `boundary_consistency`, `error_by_confidence`, `_between_expert_variance`.
- **Discussed:**
  - The consistency test only checks user groups of physically continuous classes, with jump z > 2 allowed in at most 10% of crossings.
  - Active learning's classification heuristic naturally samples densely near boundaries.
  - Where boundaries touch (e.g. MS to SGB/RGB), the experts are not extrapolating.
  - There is no single established test for this in the mixture-of-experts literature; this is our own construction. [summary]
- **References:** no direct source for the test itself. Treed-GP work on discontinuities across partitions (Gramacy & Lee 2008, NR-08) is the closest.

### NR-10 Deep ensemble with MC dropout, shared masks, defaults
- **Code:** `algorithms.neural.BatchedMLP`, `NeuralNetworkRegressor`.
- **Discussed:**
  - The default is a deep ensemble with MC dropout: 30 members, dropout 0.2, 20 passes, 600 realisations.
  - In each pass the same dropout masks apply to every row ("shared masks"), so predictions don't depend on the batch and realisations are coherent across points.
  - The masks used for prediction must also be the same on every call, so a fitted model's mean and variance are fixed functions of the input (needed for MCMC). A model built without `random_state` now draws one seed when it is constructed and keeps it (`algorithms.base`); before 15 Dec 2026 such a model drew a new seed at every prediction, so its mean changed from call to call. Different unseeded models still differ.
  - Dropout 0.1 doubled the mean error on the toy tracks. [summary]
- **References:**
  - Gal, Y. & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: representing model uncertainty in deep learning. *ICML*. https://arxiv.org/abs/1506.02142 [memory]
  - Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*. https://arxiv.org/abs/1612.01474 [memory]
  - "Brown et al. (2020)" was cited in the earlier chat for shared masks [summary]. **I could not identify or confirm this reference in this session;** treat it as unverified. The shared-mask construction rests on Gal & Ghahramani's view that each mask is one draw of the weights.

### NR-11 Warm starts and periodic full retraining
- **Code:** `algorithms.neural` (`warm_start_from`); `active.loop._train`.
- **Discussed:** Warm start, with a full retrain every 5 rounds and always before the final stopping check, because warm starts can drift. On the toy problem, warm starts gave 6× lower error at the same number of epochs. [summary]
- **References:**
  - Ash, J. T. & Adams, R. P. (2020). On warm-starting neural network training. *NeurIPS*. https://arxiv.org/abs/1910.08475 [verified]. Warm-started networks can generalise worse than fresh ones; this supports the periodic full retrain.

### NR-12 Distance to training
- **Code:** `uncertainty.TrainingDistance`.
- **Discussed:** Euclidean distance in the encoded unit box (log for log-spaced parameters). The reference is the 95% quantile of the calibration rows' distances. [summary]
- **References:**
  - Sun, Y., Ming, Y., Zhu, X. & Li, Y. (2022). Out-of-distribution detection with deep nearest neighbors. *ICML*. https://arxiv.org/abs/2204.06507 [memory]

### NR-13 Which classes get regressors
- **Code:** `component.fit_regressors`.
- **Discussed:**
  - The `acceptable` field was removed. A class gets a regressor if its rows have outputs and it has at least `min_runs` runs.
  - Classes with only some outputs get no regressor and a warning.
  - `regress_classes` is a limit switch on which classes get regressors.
  - A "single set of regressors", e.g. one RF classifier feeding three RF regressors, is supported. [summary]
- **References:** a design choice; no published method.

### NR-14 ALC and ALM; ensemble covariance; conditioning
- **Code:** `active.scores.alc_scores`, `alm_scores`; `active.selection.condition`.
- **Discussed:**
  - ALM is the variance at the candidate. ALC is the expected variance reduction over reference points (posterior samples), computed from the covariance of the coherent realisations under the linear-Gaussian (ensemble-Kalman) approximation.
  - ALC is the default. It is reliable as a ranking, not as a forecast of the error after retraining, so the predicted and realised reductions are recorded each round.
  - Greedy batches use the square-root ensemble update.
  - All of these need coherent realisations: each realisation one fixed function applied to every point, the same in every call with the same seed. Neural networks (members × shared-mask passes) and random forests (trees) have such realisations naturally; Gaussian processes use pathwise samples (NR-43). Independent normal draws at each point (the `Regressor` default) are not coherent: their covariance between points is zero, so ALC and conditioning would see only noise.
- **References:**
  - MacKay, D. J. C. (1992). Information-based objective functions for active data selection. *Neural Computation* 4(4), 590–604. https://doi.org/10.1162/neco.1992.4.4.590 [memory]
  - Cohn, D. A., Ghahramani, Z. & Jordan, M. I. (1996). Active learning with statistical models. *JAIR* 4, 129–145. https://doi.org/10.1613/jair.295 [memory]
  - Gramacy, R. B. & Lee, H. K. H. (2009). Adaptive design and analysis of supercomputer experiments. *Technometrics* 51(2), 130–145. https://doi.org/10.1198/TECH.2009.0015 [memory]
  - Leclercq, F. (2018). Bayesian optimization for likelihood-free cosmological inference. *Phys. Rev. D* 98, 063511. https://doi.org/10.1103/PhysRevD.98.063511, https://arxiv.org/abs/1805.07152 [verified]. Its ExpIntVar rule uses the same conditioning step with posterior weighting.
  - Nagpal, U. G. & Knowles, D. A. (2020). Active learning in CNNs via expected improvement maximization (DEIMOS). arXiv:2011.14015. https://arxiv.org/abs/2011.14015 [verified]
  - Evensen, G. (1994). Sequential data assimilation with a nonlinear quasi-geostrophic model using Monte Carlo methods to forecast error statistics. *J. Geophys. Res.* 99(C5), 10143–10162. https://doi.org/10.1029/94JC00572 [memory]
  - Whitaker, J. S. & Hamill, T. M. (2002). Ensemble data assimilation without perturbed observations. *Mon. Wea. Rev.* 130(7), 1913–1924. https://doi.org/10.1175/1520-0493(2002)130%3C1913:EDAWPO%3E2.0.CO;2 [memory]
  - Snoek, J. et al. (2015). Scalable Bayesian optimization using deep neural networks (DNGO). *ICML*. https://arxiv.org/abs/1502.05700 [memory]. This is the exact-conditioning alternative ("neural linear").

### NR-15 EI and PI on the log-likelihood
- **Code:** `active.scores.improvement_scores`.
- **Discussed:**
  - Your EI followed Leclercq (2018) and Brochu et al. (2010), with the network treated as an approximate GP.
  - The original code's incumbent (the network's own prediction at θ) made EI ≈ 0.4σ. The incumbent is now the best log-likelihood among simulated runs, as in Leclercq.
  - EI and PI are computed from the realisations rather than the closed form. They are unavailable in threshold mode.
- **References:**
  - Jones, D. R., Schonlau, M. & Welch, W. J. (1998). Efficient global optimization of expensive black-box functions. *J. Global Optim.* 13, 455–492. https://doi.org/10.1023/A:1008306431147 [memory]
  - Brochu, E., Cora, V. M. & de Freitas, N. (2010). A tutorial on Bayesian optimization of expensive cost functions. arXiv:1012.2599. https://arxiv.org/abs/1012.2599 [memory]
  - Leclercq (2018), NR-14. [verified]

### NR-16 Classification heuristics
- **Code:** `active.scores.classification_scores`; `algorithms.base.mutual_information`.
- **Discussed:**
  - BALD is the default; least confidence, margin and entropy are options.
  - The original `softmax` is kept as is: it applies softmax to probabilities, which compresses the score range.
  - The original `new_class` simplified to least confidence times (K−2)/(K−1), which is zero for two classes, so it was dropped.
- **References:**
  - Houlsby, N., Huszár, F., Ghahramani, Z. & Lengyel, M. (2011). Bayesian active learning for classification and preference learning. arXiv:1112.5745. https://arxiv.org/abs/1112.5745 [memory]
  - Lewis, D. D. & Gale, W. A. (1994). A sequential algorithm for training text classifiers. *SIGIR*, 3–12. https://doi.org/10.1007/978-1-4471-2099-5_1 [memory]
  - Scheffer, T., Decomain, C. & Wrobel, S. (2001). Active hidden Markov models for information extraction. *IDA*, LNCS 2189, 309–318. https://doi.org/10.1007/3-540-44816-0_31 [memory]

### NR-17 Classification target and the normalising constant τ_c
- **Code:** `active.scores.classification_target`.
- **Discussed:**
  - The target is 99%.
  - For least confidence, τ_c = 0.01. For BALD and entropy, τ_c = H_b(0.01) + 0.01 ln(K−1), which is about 0.056 nats for K = 2.
  - The bound works in one direction only, so the stopping decision uses the accuracy tests.
- **References:**
  - Cover, T. M. & Thomas, J. A. (2006). *Elements of Information Theory*, 2nd ed., Wiley, §2.10 (Fano's inequality, whose bound H_b(P_e) + P_e log(K−1) is the form used for τ_c). https://doi.org/10.1002/047174882X [memory]

### NR-18 Normalisation by stopping target; the power mean
- **Code:** `active.scores.power_mean`.
- **Discussed:**
  - Every score is divided by its value at target, so 1 means "at target".
  - Outputs are combined by a weighted power mean normalised by Σω. `p` is "sum" (A-optimal), "max" (the limit form, where weights only exclude outputs), or a real number ≥ 1 (default 4). Orders below 1 are rejected.
  - Using it to combine outputs is our design choice, bridging the A-optimal sum and minimax.
- **References:**
  - Hardy, G. H., Littlewood, J. E. & Pólya, G. (1934). *Inequalities*, Cambridge University Press, Ch. II. [memory]
  - Miettinen, K. (1999). *Nonlinear Multiobjective Optimization*, Kluwer (weighted L_p-metric method). https://doi.org/10.1007/978-1-4615-5563-6 [memory]
  - Kiefer, J. (1974). General equivalence theory for optimum designs (approximate theory). *Ann. Statist.* 2(5), 849–879. https://doi.org/10.1214/aos/1176342810 [memory]. Kiefer's φ_p family of design criteria is the matrix analogue of the power mean.

### NR-19 Adaptive output weights (and object weights)
- **Code:** `active.scores.adaptive_output_weights`; the object weights in `active.loop._acquisition_batch`.
- **Discussed:** ω_ℓ = w_ℓ · min(Q̂/f, ω_max), with cap 10. Passing outputs fade without being dropped.
- **References:** a design choice, related to the L_p scalarisation in Miettinen (1999), NR-18.

### NR-20 Combining classification and regression; adaptive α
- **Code:** `active.scores.combine_scores`, `split_fraction`; `active.view.mixture_samples`.
- **Discussed:**
  - Four combiners: "split" (default), "product" (your original AND), "sum" (target-normalised OR) and "mixture" (ALC on class-marginalised realisations).
  - α = clip(λ_c d_c / (λ_c d_c + d_r), 0.2, 0.9), with λ_c = 2, so a weak classifier gets priority. α = 1 before the regressor gate passes; a fixed α is optional.
- **References:**
  - Donmez, P., Carbonell, J. G. & Bennett, P. N. (2007). Dual strategy active learning. *ECML*, LNCS 4701, 116–127. https://doi.org/10.1007/978-3-540-74958-5_14 [memory]
  - Baram, Y., El-Yaniv, R. & Luz, K. (2004). Online choice of active learning algorithms. *JMLR* 5, 255–291. https://www.jmlr.org/papers/v5/baram04a.html [memory]

### NR-21 Candidate generation (samplers and designs)
- **Code:** `active.samplers.StretchSampler`, `ParallelTempering`, `SMC`, `SobolStream`, `random_points`, `maximin_lhs`, `gap_filling`.
- **Discussed:**
  - The stretch move is the default. PT-MCMC was rebuilt as a custom version (PTMCMCSampler did not fit batched GPU evaluation). SMC was added. Scrambled Sobol continues across rounds; random sampling is the baseline.
  - Grid, SHGO, the per-dimension KDE and mesh refinement were dropped.
  - Every sampler walks each parameter's own spacing.
- **References:**
  - Goodman, J. & Weare, J. (2010). Ensemble samplers with affine invariance. *Commun. Appl. Math. Comput. Sci.* 5(1), 65–80. https://doi.org/10.2140/camcos.2010.5.65 [memory]
  - Foreman-Mackey, D., Hogg, D. W., Lang, D. & Goodman, J. (2013). emcee: the MCMC hammer. *PASP* 125, 306. https://doi.org/10.1086/670067 [memory]
  - Vousden, W. D., Farr, W. M. & Mandel, I. (2016). Dynamic temperature selection for parallel tempering in Markov chain Monte Carlo simulations. *MNRAS* 455(2), 1919–1937. https://doi.org/10.1093/mnras/stv2422 [memory]
  - Del Moral, P., Doucet, A. & Jasra, A. (2006). Sequential Monte Carlo samplers. *J. R. Stat. Soc. B* 68(3), 411–436. https://doi.org/10.1111/j.1467-9868.2006.00553.x [memory]
  - Owen, A. B. (1998). Scrambling Sobol' and Niederreiter–Xing points. *J. Complexity* 14(4), 466–489. https://doi.org/10.1006/jcom.1998.0487 [memory]

### NR-22 Convergence diagnostics (needed only for stopping)
- **Code:** `active.samplers.autocorrelation_time`, `effective_sample_size`, `split_rhat`, `chain_report`; `active.loop._converged_chain`.
- **Discussed:**
  - Choosing runs needs exploration, not convergence, so every round has only warning checks.
  - The stopping test needs the posterior properly represented. It runs for n_steps ≥ 50τ with N_eff ≈ 2000.
  - The standard error of a q-quantile is √(q(1−q)/N_eff).
- **References:**
  - Sokal, A. (1997). Monte Carlo methods in statistical mechanics: foundations and new algorithms. In *Functional Integration*, NATO ASI Series B 361, 131–192. https://doi.org/10.1007/978-1-4899-0319-8_6 [memory]
  - Foreman-Mackey et al. (2013), NR-21.
  - Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A. & Rubin, D. B. (2013). *Bayesian Data Analysis*, 3rd ed., CRC Press (split R-hat). [memory]
  - Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: an improved R-hat. *Bayesian Analysis* 16(2), 667–718. https://doi.org/10.1214/20-BA1221 [memory]

### NR-23 Two targets: candidate chain and posterior chain
- **Code:** `active.loop._candidate_parts`, `_chain_score`, `_round_seed`, `references`.
- **Discussed:**
  - The candidate chain targets the acquisition-weighted distribution; the posterior chain targets the emulated posterior, with Σ_obs + Σ_em.
  - Two runs were chosen over importance reweighting, whose weights would be very uneven.
  - In global or threshold mode, reference points are drawn from the prior directly.
  - Within a round, the candidate chain's classifier samples (BALD's mutual information and the class probabilities in the gate) use one seed, so the chain's target is a fixed function during the round; each round gets new masks. Before 15 Dec 2026 they were redrawn at every evaluation, which made the target noisy with an MC-dropout classifier. The seed comes from `random_state` and the round number, not from the loop's generator, so the run's other random draws are unchanged.
- **Exploration to exploitation:** the candidate chain keeps the cheap score, which helps exploration. The likelihood exponent s_L can follow a schedule (`likelihood_schedule`): "progress" raises it from `schedule_start` (default 0, the prior) to 1 as the regression shortfall d_r falls, s_L = start + (end − start) min(1, 1/d_r); "rounds" raises it linearly; or your own function. Off by default, for experiments on toy models.
- **References:**
  - Kandasamy, K., Schneider, J. & Póczos, B. (2017). Query efficient posterior estimation in scientific experiments via Bayesian active learning. *Artificial Intelligence* 243, 45–56. https://doi.org/10.1016/j.artint.2016.11.002 [memory]
  - Järvenpää, M., Gutmann, M. U., Pleska, A., Vehtari, A. & Marttinen, P. (2019). Efficient acquisition rules for model-based approximate Bayesian computation. *Bayesian Analysis* 14(2), 595–622. https://doi.org/10.1214/18-BA1121 [memory]

### NR-24 Building the batch: greedy conditioning, Thompson sampling, BALD conditioning
- **Code:** `active.selection.greedy_select`, `thompson_select`, `condition_probabilities`.
- **References:**
  - Ginsbourger, D., Le Riche, R. & Carraro, L. (2010). Kriging is well-suited to parallelize optimization. In *Computational Intelligence in Expensive Optimization Problems*, 131–162. https://doi.org/10.1007/978-3-642-10701-6_6 [memory]
  - Kirsch, A., van Amersfoort, J. & Gal, Y. (2019). BatchBALD: efficient and diverse batch acquisition for deep Bayesian active learning. *NeurIPS*. https://arxiv.org/abs/1906.08158 [memory]
  - Hernández-Lobato, J. M., Requeima, J., Pyzer-Knapp, E. O. & Aspuru-Guzik, A. (2017). Parallel and distributed Thompson sampling for large-scale accelerated exploration of chemical space. *ICML*. https://arxiv.org/abs/1706.01825 [memory]
  - González, J., Dai, Z., Hennig, P. & Lawrence, N. (2016). Batch Bayesian optimization via local penalization. *AISTATS*. https://arxiv.org/abs/1505.08052 [memory] (considered, not implemented).

### NR-25 Duplicate tolerance and track merging
- **Code:** `active.selection.duplicate_tolerance`, `DuplicateFilter`.
- **Discussed:** δ = 0.1 × the median nearest-neighbour distance of the training runs, which adapts as the data get denser. Candidates differing only in age are one MESA run.
- **References:** a design choice; no published method.

### NR-26 Simulator failures
- **Code:** `active.selection.failure_probability`; `active.loop.ingest`.
- **Discussed:**
  - A failed run is first retried with jittered inputs (`max_retries = 2`, jitter std 0.005 of each numeric input's range in its own spacing, always around the original point; categories are never jittered). Only when every retry fails is the original point recorded as a failure.
  - Your bridge can report a broad termination category per run (`termination_column`, mapped by `termination_map` to "success" (a physical stopping condition), "no_convergence" (retried, then a failure) or "nonphysical" (an un-physical stop: rows kept as `nonphysical_class` if set, otherwise recorded as a bad outcome; never retried)).
  - Every run's outcome (success, fixed by a retry, persistent no-convergence, non-physical) is recorded at its simulator inputs. A run-level random-forest classifier with balanced class weights estimates P(bad) once there are 20 bad and 20 good runs (`failure_model = "auto"`), with a held-out check (accuracy, Brier score); nearest neighbours before that. Candidates are penalised by score × (1 − P(bad)). The emulator's inputs are unchanged. A hard-constraint option is deferred.
- **References:**
  - Lee, H. K. H., Gramacy, R. B., Linkletter, C. & Gray, G. A. (2011). Optimization subject to hidden constraints via statistical emulation. *Pacific J. Optim.* 7(3), 467–478. Tech report: https://tr.soe.ucsc.edu/research/technical-reports/UCSC-SOE-10-10 [verified authors, title and report; journal volume from memory]
  - Marcy & Storlie (2020), NR-08. [verified]

### NR-27 Cost-aware acquisition
- **Code:** `active.selection.cost_adjusted`.
- **Discussed:** a / ĉ^γ, off by default (γ = 0), with runtime learnt as an extra output.
- **References:**
  - Snoek, J., Larochelle, H. & Adams, R. P. (2012). Practical Bayesian optimization of machine learning algorithms. *NeurIPS*. https://arxiv.org/abs/1206.2944 [memory]

### NR-28 The stopping test, pre-check and forecast
- **Code:** `active.targets.regression_statistic`, `learning_curve_forecast`; `active.loop._checks`, `full_check`.
- **Discussed:**
  - Every output needs σ_em/σ_obs < f at the 95% quantile over the posterior. f = 0.1 is the default (0.01 optional); you asked for an order of magnitude, ideally two.
  - The pre-check uses margin 0.1 for 2 consecutive rounds, together with test-set calibration, the classifier tests and boundary consistency.
  - The learning curve is reported only.
- **References:**
  - Cortes, C., Jackel, L. D., Solla, S. A., Vapnik, V. & Denker, J. S. (1994). Learning curves: asymptotic values and rate of convergence. *NIPS* 6, 327–334. https://proceedings.neurips.cc/paper/1993/hash/1aa48fc4880bb0c9b8a3bf979d3b917e-Abstract.html [memory; check the link]
  - Hestness, J. et al. (2017). Deep learning scaling is predictable, empirically. arXiv:1712.00409. https://arxiv.org/abs/1712.00409 [memory]
  - Mosteller, F. (1946). On some useful "inefficient" statistics. *Ann. Math. Statist.* 17(4), 377–408. https://doi.org/10.1214/aoms/1177730881 [memory] (the variance of sample quantiles).

### NR-29 Classification stopping test: per-class 99%, Wilson bounds, rule of three
- **Code:** `active.targets.class_metrics`, `wilson_interval`, `rule_of_three_runs`, `local_class_accuracy`.
- **Discussed:**
  - For every accepted class, recall and precision must each be ≥ 0.99. The local expected accuracy over the posterior must also be ≥ 0.99.
  - Point estimates are the default. The "bound" option requires the Wilson lower bounds, with the effective count taken as runs, not rows.
  - About 300 runs per class are needed to confirm 99%.
- **References:**
  - Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *JASA* 22(158), 209–212. https://doi.org/10.1080/01621459.1927.10502953 [memory]
  - Hanley, J. A. & Lippman-Hand, A. (1983). If nothing goes wrong, is everything all right? Interpreting zero numerators. *JAMA* 249(13), 1743–1745. https://doi.org/10.1001/jama.1983.03330370053031 [memory]
  - Brown, L. D., Cai, T. T. & DasGupta, A. (2001). Interval estimation for a binomial proportion. *Statist. Sci.* 16(2), 101–133. https://doi.org/10.1214/ss/1009213286 [memory]

### NR-30 Test-set calibration check in the pre-check
- **Code:** `active.loop._calibration_check`.
- **Discussed:**
  - Coverage is the fraction of test rows whose true value lies within the emulator's own calibrated interval (±1σ for 68.3%, ±1.96σ for 95%). It checks that the error bars are honest, not that they are small (that is the tolerance test).
  - A test fails only for under-coverage: p < c − z* SE. The standard error is cluster-robust with runs as the independent units, since rows along a track are correlated. z* is the Bonferroni-corrected one-sided quantile at `calibration_alpha` / (number of tests), with `calibration_alpha = 0.05`, so the chance of any false alarm is at most 5%. This replaces my earlier "2 standard errors with rows as independent", which was too strict.
- **References:**
  - Brown, Cai & DasGupta (2001), NR-29 (the standard error of a proportion).
  - Cameron & Miller (2015), NR-02 (cluster-robust standard errors).
  - Dunn, O. J. (1961). Multiple comparisons among means. *JASA* 56(293), 52–64. https://doi.org/10.1080/01621459.1961.10482090 [memory] (the Bonferroni correction).

### NR-31 Track thinning
- **Code:** `active.thinning.thin_track`, `thin_frame`.
- **Discussed:**
  - MESA's dense steps come from fast evolution (useful) or solver trouble (redundant).
  - Thinning is optional and off by default (`thinning = True` to use it). When on, tracks are thinned by distance along the track in the outputs and in the inputs that vary along it (age), with Δs = 0.25. Each varying input is measured in its own spacing (its ParameterSet unit-box coordinate: log if the age Parameter is log-spaced, linear otherwise), with scale `input_scale = 0.02` of its range. Where neither the outputs nor the inputs change significantly, the track is thinned.
  - Age stays an emulator input, and log age is recommended for it; swapping age and EEPs is for later.
  - Rows either side of class changes are always kept, plus a minimum number of rows per track.
- **References:**
  - Dotter, A. (2016). MESA Isochrones and Stellar Tracks (MIST) 0: methods for the construction of stellar isochrones. *ApJS* 222(1), 8. https://doi.org/10.3847/0067-0049/222/1/8, https://arxiv.org/abs/1601.05144 [memory]

### NR-32 The Latin hypercube seed
- **Code:** `active.loop.seed_batch`; `active.samplers.maximin_lhs`.
- **Discussed:** One maximin Latin hypercube per combination, of size max(1000, 10 × the number of continuous MESA inputs).
- **References:**
  - McKay, M. D., Beckman, R. J. & Conover, W. J. (1979). A comparison of three methods for selecting values of input variables in the analysis of output from a computer code. *Technometrics* 21(2), 239–245. https://doi.org/10.1080/00401706.1979.10489755 [memory]
  - Morris, M. D. & Mitchell, T. J. (1995). Exploratory designs for computational experiments. *J. Stat. Plan. Inference* 43(3), 381–402. https://doi.org/10.1016/0378-3758(94)00035-T [memory]
  - Loeppky, J. L., Sacks, J. & Welch, W. J. (2009). Choosing the sample size of a computer experiment: a practical guide. *Technometrics* 51(4), 366–376. https://doi.org/10.1198/TECH.2009.08040 [memory] (the "10 d" rule).

### NR-33 Test runs chosen outside the acquisition
- **Code:** `active.loop._acquisition_batch`; `emulator.add_data(roles=...)`.
- **Discussed:** Each round's test runs are half gap-filling and half drawn at random from the posterior (or reference) samples, so the test set is not biased towards hard regions and checks accuracy where the posterior lies.
- **References:** a design choice; for maximin see Johnson, Moore & Ylvisaker (1990), NR-05.

### NR-34 Observations: values, σ, diagonal Σ_obs, log conversion
- **Code:** `active.targets.Observations`.
- **Discussed:**
  - Each object has a value and σ for every output, and the outputs are independent, so Σ_obs is diagonal.
  - The regressors never predict the error.
  - The conversion σ_log = σ/(y ln 10) is first order.
  - An observed value decides *where* accuracy is needed; σ decides *how much*.
- **References:**
  - Oehlert, G. W. (1992). A note on the delta method. *Am. Stat.* 46(1), 27–29. https://doi.org/10.1080/00031305.1992.10475842 [memory]

### NR-35a Accepted classes and the physical-validity check
- **Code:** `active.loop.accepted`, `_acceptance_weights`, the `validity` and `nonphysical_class` options.
- **Discussed:**
  - Classes without outputs (failed or non-physical rows) are not accepted by default, and are excluded from the tolerances and the stopping test. Points are weighted by P(accepted | θ), or dropped by their predicted class with `gate = "hard"`. A class still waiting for enough runs stays accepted, so it still needs accuracy.
  - The physical-validity check is optional, since whether an output is non-physical can't be known from the inputs alone everywhere. Rejected rows are labelled `nonphysical_class` and their outputs removed, so the classifier learns where that region is.
- **References:** Marcy & Storlie (2020), NR-08; Lee et al. (2011), NR-26.

### NR-35 Threshold mode
- **Code:** `active.targets.Thresholds`, `prior_draws`.
- **Discussed:**
  - Tolerances are required for every output. They are absolute in the emulator's spacing by default, or relative.
  - They apply to the 1σ error by default; `tolerance_coverage = 0.95` compares the 95% half-width instead.
  - The reference distribution is the prior by default, or user draws or a sampler.
  - q = 95% by default (99% optional; 100% advised against).
  - When both modes are given, the stricter applies at each point.
- **References:** a design choice; Kandasamy et al. (2017) and Järvenpää et al. (2019), NR-23, for accuracy weighted by a target distribution.

### NR-36 Multiple observed objects
- **Code:** `active.loop.references` (one posterior chain per object), the object weights in `_acquisition_batch`, and the mixture likelihood in `_candidate_parts`.
- **Discussed:** K objects, default 1. ALC's reference points are the union of the objects' posterior samples. Stopping must pass for every object. You choose whether to pass all objects or a representative sample.
- **References:** a design choice.

### NR-37 Pending runs
- **Code:** `active.loop` module docstring; `propose_batch` refuses while a batch is pending.
- **Discussed:** Not implemented, since you don't retrain while MESA runs are pending.
- **References:** Ginsbourger et al. (2010), NR-24 (for conditioning on pending runs, if needed later).

### NR-38 CMD likelihood (inference stage)
- **Code:** `ale/cmd.py` (`Population`, `PowerLaw`, `Gaussian`, `VoronoiCells`, `CMDLikelihood`).
- **Discussed:**
  - Inference runs over function parameters φ (IMF slope, the μ and σ of Gaussian Z or Y, a narrow Gaussian in age); these are not active-learning parameters.
  - The Voronoi cells come from the observed stars, so their areas are constant in φ and drop out of the likelihood.
  - Both the multinomial likelihood, Σ n_b log P_b, and the Poisson likelihood are implemented; n_b is kept per cell.
  - P_b is computed either by reweighting (default, with N_eff monitored) or by fresh draws with common random numbers.
  - Common random numbers apply to the emulator realisations too: `CMDLikelihood` draws one seed when it is built (`_view_seed`), so realisation r is the same function of θ at every φ. Before 15 Dec 2026 the fresh path drew a new seed at every call, which made `"marginalise"` and `"plugin"` noisy in φ for seed-dependent emulators (MC-dropout networks); random forests were unaffected. `goodness_of_fit` uses P_b averaged over the realisations.
  - Photometric errors and completeness are user inputs. Distance and extinction are fixed.
  - Contamination ε can be fitted (default), taken from a control field, or fixed.
  - The emulator-error treatment is required with no default, because that decision was deferred.
- **References:**
  - Dolphin, A. E. (2002). Numerical methods of star formation history measurement and applications to seven dwarf spheroidals. *MNRAS* 332(1), 91–108. https://doi.org/10.1046/j.1365-8711.2002.05271.x [memory]
  - Cappellari, M. & Copin, Y. (2003). Adaptive spatial binning of integral-field spectroscopic data using Voronoi tessellations. *MNRAS* 342(2), 345–354. https://doi.org/10.1046/j.1365-8711.2003.06541.x [memory]
  - Schaap, W. E. & van de Weygaert, R. (2000). Continuous fields and discrete samples: reconstruction through Delaunay tessellations. *A&A* 363, L29–L32. https://arxiv.org/abs/astro-ph/0011007 [memory]
  - Barlow, R. & Beeston, C. (1993). Fitting using finite Monte Carlo samples. *Comput. Phys. Commun.* 77(2), 219–228. https://doi.org/10.1016/0010-4655(93)90005-W [memory]
  - Hogg, D. W., Bovy, J. & Lang, D. (2010). Data analysis recipes: fitting a model to data. arXiv:1008.4686. https://arxiv.org/abs/1008.4686 [memory]
  - Salpeter, E. E. (1955). The luminosity function and stellar evolution. *ApJ* 121, 161. https://doi.org/10.1086/145971 [memory]
  - Mosimann, J. E. (1962). On the compound multinomial distribution, the multivariate β-distribution, and correlations among proportions. *Biometrika* 49(1/2), 65–82. https://doi.org/10.1093/biomet/49.1-2.65 [memory] (Dirichlet-multinomial).
  - Kish, L. (1965). *Survey Sampling*, Wiley [memory] (effective sample size (Σw)²/Σw²).
  - Glasserman, P. & Yao, D. D. (1992). Some guidelines and guarantees for common random numbers. *Management Science* 38(6), 884–908. https://doi.org/10.1287/mnsc.38.6.884 [memory]

### NR-39 Magnitudes from MESA custom colors
- **Code:** the `magnitudes` argument of `cmd.CMDLikelihood`.
- **Discussed:** Magnitudes come from MESA's `custom_colors` and are emulated directly as outputs. Distance and extinction are applied afterwards.
- **References:**
  - Miller, N., Joyce, M. & Mocz, P. (2026). Custom Colors: a module for computing synthetic photometry on-the-fly in stellar evolution calculations, integrated with MESA and usable with other stellar evolution codes. arXiv:2608.04211. https://arxiv.org/abs/2608.04211 [verified]
  - MESA documentation, custom_colors test suite. https://docs.mesastar.org/en/stable/test_suite/custom_colors.html [verified]

### NR-40 Hierarchical inference with shared emulator error (deferred)
- **Code:** none yet; noted in the design doc.
- **Discussed:** I had first presented the shared-error formula without a source, which was corrected. It will be designed with the inference stage. [summary]
- **References:** Kennedy & O'Hagan (2001), NR-01; Higdon et al. (2004), NR-01.

### NR-41 Mixture moments: within and between variance
- **Code:** `algorithms.base.mixture_moments`; `emulator.class_mixture`.
- **Discussed:** The within-class variance is the experts' own variance; the between-class variance is their probability-weighted disagreement (the law of total variance). Combining both in the inference likelihood is planned. [summary]
- **References:** Lakshminarayanan et al. (2017), NR-10 (mixture moments of an ensemble).

### NR-42 Training processes per device
- **Code:** `emulator._train_processes`.
- **Discussed:** One spawned process per device; an engineering choice, with no methodology attached. [summary]
- **References:** PyTorch multiprocessing notes. https://pytorch.org/docs/stable/notes/multiprocessing.html [memory]

### NR-43 Pathwise realisations for Gaussian processes
- **Code:** `algorithms.pathwise`; `GaussianProcessRegressor.predict_samples` and `SparseGPRegressor.predict_samples` (option `n_features`, default 1024).
- **Discussed:**
  - Before 15 Dec 2026, `gaussian_process` and `sparse_gp` used the default independent normal draws, so their realisations were not coherent (correlation ≈ 0 between nearly identical inputs, and dependent on the rest of the batch). ALC, conditioning, Thompson sampling and the CMD emulator-error options did not work with them; in the CMD likelihood the emulator errors averaged out over the synthetic population, so the emulator-error spread was too small.
  - Each realisation is now a pathwise posterior sample: a prior draw with random Fourier features plus the data correction (Matheron's rule). Exact GP: f(x) = g(x) + k(x, X)(K + s²I)⁻¹(y − g(X) − ε). Sparse GP: f(x) = μ₀ + g(x) + k(x, Z)K_ZZ⁻¹(u − g(Z)), with u = Lv and v drawn from GPyTorch's whitened variational distribution. The random pieces depend only on the seed and are cached, so a seed gives the same functions in every call and batch.
  - Variance correction (a choice made here; see Part 2, item 12): each realisation's deviation from the mean is rescaled point by point so that its variance equals the model's predictive variance. Without it, exact-GP realisations were too narrow (0.2–0.7 of the predictive variance) when the fitted length scales are long relative to the data, and more features did not help, because the posterior variance there comes from the Matérn kernel's heavy spectral tail. The scale factor is computed in closed form and is a fixed smooth function of x, so coherence is kept; marginal variances are exact and correlations between points come from the pathwise construction.
- **References:**
  - Wilson, J. T., Borovitskiy, V., Terenin, A., Mostowsky, P. & Deisenroth, M. P. (2020). Efficiently sampling functions from Gaussian process posteriors. *ICML*, PMLR 119, 10292–10302. https://arxiv.org/abs/2002.09309 [verified]
  - Wilson, J. T., Borovitskiy, V., Terenin, A., Mostowsky, P. & Deisenroth, M. P. (2021). Pathwise conditioning of Gaussian processes. *JMLR* 22(105), 1–47. https://jmlr.org/papers/v22/20-1260.html [verified]
  - Rahimi, A. & Recht, B. (2007). Random features for large-scale kernel machines. *NeurIPS* 20, 1177–1184. https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines [verified]

---

## Part 2 — Deviations and assumptions in the code to review

1. **Failures (NR-26).** The design said failures would be learnt "as a class without outputs". A failed MESA run has no rows, so the code instead retries it with a jitter (`max_retries = 2`), records every run's outcome, and penalises candidates with a run-level failure classifier (random forest; nearest neighbours until 20 bad runs). The thresholds (20 bad and 20 good runs, a 20% held-out check) are my choices.
2. **Candidate chain score (NR-23).** The chain uses a cheap point-wise score: the σ ratio, and BALD from the classifier's mutual information. ALC and conditioning are applied only to the final candidate pool, because ALC inside the chain would evaluate the whole reference set at every step. This is my implementation choice.
3. **Input scale in thinning.** `input_scale = 0.02` (of each varying input's range, in its own spacing) is an assumed default: with nothing else changing, it keeps about 200 rows over a track spanning the full age range. Set it for your tracks.
4. **Calibration check (NR-30).** Now cluster-robust by run with a Bonferroni correction (family-wise α = 0.05). The choice of α is mine.
5. **Full check in threshold mode.** It draws 4 × `n_references` reference points rather than running a chain.
6. **Default chain lengths:** `burn_in = 200` and `chain_steps = 10000` per round (raised from 200, then 1000, on 19 Nov 2026, to put a round's sampling on the same scale as retraining or one long MESA run); the full check starts from `chain_steps` and doubles up to `full_max_steps = 100000`. Measured times are in each round's record (`timings`).
7. **Mixture combiner.** It evaluates every class's expert at every candidate, which costs C times as much. Its class draws use one uniform per realisation, so they are coherent across points.
8. **BALD conditioning** applies the square-root update to log-probabilities. It's an approximation; BatchBALD is the exact method.
9. **Posterior chains per object** run one after another. They could be batched together later.
10. **The CMD emulator-error treatment** must be chosen explicitly: there is no default.
11. **"Brown et al. (2020)" for shared masks (NR-10)** could not be confirmed.
12. **Variance correction of pathwise GP realisations (NR-43).** Rescaling each realisation's deviation to the predictive variance is my addition to the published method. It makes the marginal variances exact; the correlations between points remain those of the random-feature construction.
13. **Seeds (NR-10, NR-23).** An unseeded model draws its seed at construction; the candidate chain's round seed is derived from `random_state` (0 when it is `None`) and the round number. These are my choices.
14. **Ill-conditioned exact GPs (NR-43).** With the default `jitter = 1e-8` and very long fitted length scales, realisations change slightly with the rest of the batch: about 0.1% of the predictive std for typical points, up to a few per cent for nearly identical inputs. scikit-learn's own predictions show the same effect at about 0.1%; it comes from the conditioning of the fit. A larger jitter (e.g. 1e-6) reduces it by more than an order of magnitude; the default is unchanged.

---

## Part 3 — Further recommended reading

- Sacks, J., Welch, W. J., Mitchell, T. J. & Wynn, H. P. (1989). Design and analysis of computer experiments. *Statist. Sci.* 4(4), 409–423. https://doi.org/10.1214/ss/1177012413 [memory]
- Santner, T. J., Williams, B. J. & Notz, W. I. (2018). *The Design and Analysis of Computer Experiments*, 2nd ed., Springer. https://doi.org/10.1007/978-1-4939-8847-1 [memory]
- Gramacy, R. B. (2020). *Surrogates: Gaussian Process Modeling, Design, and Optimization for the Applied Sciences*, CRC Press. https://bobby.gramacy.com/surrogates/ [memory]
- Settles, B. (2009). Active learning literature survey. *Computer Sciences Technical Report 1648*, University of Wisconsin–Madison. https://burrsettles.com/pub/settles.activelearning.pdf [memory]
- Seo, S., Wallat, M., Graepel, T. & Obermayer, K. (2000). Gaussian process regression: active data selection and test point rejection. *IJCNN*. https://doi.org/10.1109/IJCNN.2000.861310 [memory]
- Gramacy, R. B. & Lee, H. K. H. (2010). Optimization under unknown constraints. arXiv:1004.4027. https://arxiv.org/abs/1004.4027 [verified]
- Gutmann, M. U. & Corander, J. (2016). Bayesian optimization for likelihood-free inference of simulator-based statistical models (BOLFI). *JMLR* 17(125), 1–47. https://jmlr.org/papers/v17/15-017.html [memory]
- Alsing, J., Charnock, T., Feeney, S. & Wandelt, B. (2019). Fast likelihood-free cosmology with neural density estimators and active learning. *MNRAS* 488(3), 4440–4458. https://arxiv.org/abs/1903.00007 [verified arXiv]
- Teye, M., Azizpour, H. & Smith, K. (2018). Bayesian uncertainty estimation for batch normalized deep networks. *ICML*. https://arxiv.org/abs/1802.06455 [verified]
- Fort, S., Hu, H. & Lakshminarayanan, B. (2019). Deep ensembles: a loss landscape perspective. arXiv:1912.02757. https://arxiv.org/abs/1912.02757 [memory]
- Ranjan, P., Bingham, D. & Michailidis, G. (2008). Sequential experiment design for contour estimation from complex computer codes. *Technometrics* 50(4), 527–541. https://doi.org/10.1198/004017008000000541 [memory] (active learning of boundaries).
- Thompson, W. R. (1933). On the likelihood that one unknown probability exceeds another in view of the evidence of two samples. *Biometrika* 25(3/4), 285–294. https://doi.org/10.2307/2332286 [memory]
- Earl, D. J. & Deem, M. W. (2005). Parallel tempering: theory, applications, and new perspectives. *Phys. Chem. Chem. Phys.* 7, 3910–3916. https://doi.org/10.1039/B509983H [memory]
- Kitagawa, G. (1996). Monte Carlo filter and smoother for non-Gaussian nonlinear state space models. *J. Comput. Graph. Stat.* 5(1), 1–25. https://doi.org/10.1080/10618600.1996.10474692 [memory] (systematic resampling).
- Jasra, A., Stephens, D. A., Doucet, A. & Tsagaris, T. (2011). Inference for Lévy-driven stochastic volatility models via adaptive sequential Monte Carlo. *Scand. J. Stat.* 38(1), 1–22. https://doi.org/10.1111/j.1467-9469.2010.00723.x [memory] (adaptive tempering steps).
- Gelman, A. & Rubin, D. B. (1992). Inference from iterative simulation using multiple sequences. *Statist. Sci.* 7(4), 457–472. https://doi.org/10.1214/ss/1177011136 [memory]
- Cash, W. (1979). Parameter estimation in astronomy through application of the likelihood ratio. *ApJ* 228, 939–947. https://doi.org/10.1086/156922 [memory] (Poisson likelihood for binned counts).
- Harris, J. & Zaritsky, D. (2001). A new method for determining star formation histories: StarFISH. *ApJS* 136(1), 25–40. https://doi.org/10.1086/321792 [memory]
- Paxton, B. et al. (2011). Modules for Experiments in Stellar Astrophysics (MESA). *ApJS* 192(1), 3. https://doi.org/10.1088/0067-0049/192/1/3 [memory]
- Paxton, B. et al. (2018). MESA: convective boundaries, element diffusion, and massive star explosions. *ApJS* 234(2), 34. https://arxiv.org/abs/1710.08424 [verified arXiv] (Appendix A covers the earlier bolometric-correction colors module).
- Vlachos, A. (2008). A stopping criterion for active learning. *Computer Speech & Language* 22(3), 295–312. https://doi.org/10.1016/j.csl.2007.12.001 [memory]
- Breiman, L. (2001). Random forests. *Machine Learning* 45, 5–32. https://doi.org/10.1023/A:1010933404324 [memory]
