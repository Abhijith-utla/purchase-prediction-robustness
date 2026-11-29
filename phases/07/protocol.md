# Frozen methodological protocol OSPI-RANK-PERSISTENCE-v1 (Phase 07; pending human approval)

Authority: `configs/protocol_v1.json` (machine-readable) + `configs/phase04_search_space.json`, `phase05_corruption.json`, `phase06_statistics.json` + `src/ospi_*.py`. This document is the human-readable consolidation; on conflict the machine files win. Hashes of everything are in `phases/07/freeze_record.json`. This is **stage 1 of 3** (methodology). Stage 2 (Phase 08) produces development-derived values; stage 3 (final execution lock) freezes them before any test access. Nothing in this freeze depends on a Phase 08 output. No test feature or label was accessed.

## 1. Scientific design
- **Question.** Do the rankings of L2 logistic regression (LR), random forest (RF) and XGBoost (XGB), with Dummy (prior) as reference, persist when behavioral features are unavailable at prediction time? Primary metric: average precision (AP, step-wise); prevalence (about 0.155) is the expected AP of an uninformative ranking, not a bound.
- **Data.** UCI OSPI, 12,330 sessions; stratified-group split (canonical typed 16-predictor key), 9,864 development rows in 5 registered folds, 2,466 protected test rows (vault, human-held). Raw SHA-256 `b3055ee3...e0d9`.
- **Panels.** NPV (16 predictors, primary) and FULL (17, adds PageValues).
- **Hypotheses and estimands.** H1 (confirmatory): pairwise ordering persistence on NPV in the 4 primary conditions (random masking 0.20 averaged over 10 stored mask draws; outages of counts, durations, analytics_bounce_exit). H2 differential degradation, H3a-c PageValues/panel effects (secondary, pre-specified), H4 and others exploratory. Estimands: D_ab(c) = AP_a(c) - AP_b(c); C_ab(c) = D_ab(c) - D_ab(clean). Definitions: `phases/06/hypothesis_contrast_matrix.md`.
- **Contribution boundaries.** Descriptive robustness study on one dataset under synthetic feature unavailability; no claim about real outage mechanisms, other datasets or causal PageValues effects; H5 adaptation **omitted** from the confirmatory study (`phases/02/contribution_boundaries.md`).

## 2. Models, preprocessing, search, selection
Common pipeline (training-fold mean/mode imputation, log1p+standardize numerics, one-hot nominal identifiers; no resampling or class weights). Dummy (prior); LR (L2, lbfgs, max_iter 5000); RF (500 trees); XGB (hist, subsample 0.8). 12 registered configurations per learned model (`configs/phase04_search_space.json`, equality with `src/ospi_pipeline.py` checked mechanically). Selection: float64 mean of per-fold clean AP over the 5 folds; exact ties -> lower complexity -> earlier config. Model seed 42.

## 3. Corruption
Exact per-column MCAR-style sampling without replacement over the 9 behavioral cells (8 context features never masked): levels 0.05/0.10/0.20/0.40, 10 seeds (indices 0-9), nested across levels; masks are a function of the evaluated id set, generated once, stored with fingerprints, never regenerated in a bootstrap. Group outages: counts, durations, analytics_bounce_exit (both panels), pagevalues (FULL only). O1: every same-size subset (NPV 56 + 28; FULL 84 + 36 + 9). Condition ids: `clean`, `rand:0.20:s03`, `group:counts`, `subset:k3:d07`.

## 4. Tiers
| Tier | Content | Final-batch artifacts |
|---|---|---|
| core (confirmatory H1) | NPV, base, 4 models x 14 conditions | 56 |
| secondary (pre-specified) | NPV rand 0.05/0.10/0.40; FULL all 45 conditions | 300 |
| appendix | S1 native NaN (RF, XGB), S2 median/mode fill (LR, RF, XGB; Dummy excluded, D-0085), O1 (LR, RF, XGB) | 1,084 |
| total | | **1,440** |
Exploratory by definition: H4, secondary metrics, S1, S2, O1, development evaluation, error analysis.

## 5. Statistics (frozen; details `configs/phase06_statistics.json`)
- Margins fixed (D-0077): 0.02 AP pairwise equivalence, 0.02 differential degradation, 0.05 AP PageValues; never enlarged by uncertainty. D-0070 and D-0075 are SUPERSEDED and inactive.
- Metrics: AP (primary), ROC-AUC, F1/precision/recall at the frozen threshold, prevalence, relative degradation (undefined if clean AP <= 0), retained fraction (only if AP_clean - prevalence >= 0.05).
- Thresholds: learned models: F1-maximising threshold on pooled stage-1 OOF predictions of the selected config (ties -> larger), fixed under corruption. **Dummy: predefined threshold 0.0 (always positive), independent of any prediction.** No threshold is ever derived from test predictions.
- Inference: duplicate-group cluster bootstrap, B = 5,000, shared weights, per-draw AP then mean; two-way (sessions x mask draws) primary interval for random masking; single-step max-t simultaneous intervals. Approximate and conditional on fitted pipelines (synthetic coverage 0.923 at B=500, 0.940 at B=2000; nominal 0.95).
- **Bootstrap validity rules.** Any dropped replicate warns and is counted; fewer than 95% or fewer than 1,000 valid replicates raises `BootstrapFailure` (no interval reported); single-class replicates discarded, flagged above 0.1%.
- Families: H1 A (3 clean), B (12 corrupted), C (12 change), each at 0.05/3 with max-t; H3c explicit 45-interval family (secondary).
- **H1 classification.** Interval classes meaningful_pos / resolved_pos_uncertain / negligible_pos / equivalent / unresolved and mirrors. Cell outcomes keep direction and magnitude separate. A credible but practically negligible reversal is **reported as a directional reversal** (`reversed_credible_negligible`, counted in `negligible_reversals`), is never classified as persistence, and does not establish a practically meaningful reversal (D-0083 with the human's interpretation). Verdict status: falsified, contradictory, inconclusive, supported, supported_direction_only, not_supported; scope `complete_ordering` only when all 3 pairs x all 4 primary conditions are present and eligible (exact grid enforced; missing or extra cell = error), otherwise `resolved_pairs_only`. The study reports strict ranking persistence and practically meaningful ranking stability as separate conclusions.
- Result artifacts keep estimates and endpoints: H1 (27 intervals) and H3c (45 intervals: NPV, FULL, contrast x hat/lo/hi) are stored with critical values and valid-replicate counts, not only labels.

## 6. Sensitivities and error analysis
S1 (native NaN, RF/XGB) and S2 (median/mode, LR/RF/XGB) reuse the selected hyperparameters and are fitted as separate pipelines; clean predictions are compared with the primary pipeline. Error analysis (D-0086): descriptive; frozen thresholds and pipelines; slices VisitorType, Weekend, SpecialDay>0, ProductRelated tercile (cutoffs from development rows), PageValues==0 (FULL); per slice n, prevalence, AP, recall and precision with cluster-bootstrap intervals, no significance claims; development out-of-fold predictions first, test predictions only after the reveal and then labelled exploratory.

## 7. Development execution plan (Phase 08; details `phases/07/phase08_execution_plan.md`)
Selection (12 configs x 5 folds, 370 fits) -> nested CV (outer = registered folds, inner = other 4; 1,440 inner fits, 40 outer refits) -> pair orientation (nested pooled outer clean AP, NPV) -> thresholds -> final refits (18) -> development pilots of the corruption machinery (NPV mandatory, 280 predictions; FULL optional) -> development-only precision analysis (states resolvable differences; cannot change margins or rules) -> optional training-seed diagnostic (100 fits; lowest priority). Consistent fallback only by recorded human decision: nested CV on NPV for all three learned models (720 + 20), FULL orientation reuses NPV, FULL selection-CV numbers labelled selection-biased.
- **Failed fits** (exception or non-finite predictions): logged, excluded from selection, never imputed; all configs failed -> stop. ConvergenceWarning: logged, not a failure. **Missing results:** expected id without DONE ledger entry and hash-verified artifact = MISSING; mandatory tiers need zero MISSING/FAILED before the lock; appendix gaps are reported as gaps.
- **Verification:** training-only fitting, prediction finiteness and id sets, artifact hashes, S1/S2 clean-prediction comparison, mask fingerprints and order/id alignment.

**Deviations after pilots.** Once Phase 08 pilots produce corrupted-condition results (development only), deviations are allowed only for implementation bugs, are logged and human-approved, and may not change margins, conditions, levels, seeds, search spaces or H1/H3 rules (`post_pilot_rule`).

## 8. Execution rules (D-0088)
Resumable ledger (`results/ledger/*.jsonl`, append-only); cache key = hash of task spec, train id set, code, dependency versions, dataset/split hashes **and the artifact hashes of every upstream dependency**; at most 6 single-threaded worker processes; priority required before optional; all runs via `tools/run_logged.py`; no AI calls in routine computation.

## 9. Freeze sequence
(1) This freeze (rules). (2) Phase 08 produces selected configs, thresholds, orientations, fitted models (deviations logged and human-decided). (3) Final execution lock freezes those values, fitted-pipeline hashes, code, environment and complete manifests; only then, with human authorization, test features leave the vault, masks are generated once and stored, predictions are saved and hashed, and the human runs the scorer.

## 10. Residual limitations
Single dataset and split; synthetic missingness; approximate bootstrap coverage; development-only values are provisional until the lock; public-dataset reconstruction and provider-side retention are procedural risks (R-0012..R-0020); compute estimate provisional (about 21 CPU-h central).
