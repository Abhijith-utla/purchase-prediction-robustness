# Phase 06 metric definitions (PROVISIONAL; `src/ospi_stats.py`, `configs/phase06_statistics.json`)

## Primary: Average Precision (AP)
For scores s_i and labels y_i, sort by score descending; at each **distinct** score threshold k let P_k = TP_k/(TP_k+FP_k) and R_k = TP_k/P. **AP = sum_k (R_k - R_{k-1}) P_k** (R_0 = 0): a step-wise sum with tied scores collapsed, no interpolation. It equals `sklearn.metrics.average_precision_score` (scikit-learn 1.7.2; tested to 1e-12 including ties and integer weights equal to duplicated rows). **It is not trapezoidal PR-AUC** (`auc(recall, precision)`), which interpolates linearly and gives a different number (tested; published PR-AUC values are therefore not assumed to equal our AP, D-0017). Constant scores give AP = prevalence of the evaluated sample exactly; this is the Dummy value and the expected AP of an uninformative ranking, not a lower bound for a learned model. Weighted AP (bootstrap multiplicities) uses the same formula with weighted counts. A replicate with no positives or no negatives is undefined (nan).
**Random-masking statistic:** AP is computed **per mask draw**, then averaged over the 10 stored draws; predictions are never averaged across draws.

## Secondary (reported with the primary AP; none is a selection criterion; accuracy is never primary on 15.5%-prevalence data)
- **ROC-AUC:** Mann-Whitney form, tied scores count 1/2 (matches `roc_auc_score`, tested with weights).
- **Threshold metrics at one fixed threshold t per (model, panel):** predict positive if score >= t. Precision TP/(TP+FP) (**0 and flagged `precision_undefined` if nothing is predicted positive**), recall TP/(TP+FN), F1 = 2TP/(2TP+FP+FN) (0 if the denominator is 0), balanced accuracy = (recall + TN/(TN+FP))/2, accuracy = (TP+TN)/n. Recall or specificity undefined (a class absent in the replicate): nan, replicate discarded and counted.
- **Threshold selection (development only):** t maximizes F1 over the distinct scores of the pooled **stage-1 selection-CV out-of-fold predictions of the selected configuration** (a single configuration over five folds, each trained on 80% of the development data; the final 100% refit may have a slightly shifted score scale, a stated limitation); ties go to the larger t; **Dummy:** pooled out-of-fold Dummy scores are not constant (fold priors differ), so no search is run; the Dummy threshold is the minimum of its final scores, i.e. every session is predicted positive. **t is fixed under corruption** (the deployed rule does not adapt); precision/recall shifts under masking are therefore part of the reported degradation. No test score is used for any threshold.

## Degradation and paired quantities (sign conventions)
- **Absolute degradation** Delta_m(c) = AP_m(clean) - AP_m(c); positive = loss.
- **Relative degradation** Delta_m(c) / AP_m(clean), the fraction of clean AP lost (not clipped; negative if corruption raised AP); **undefined (nan, counted and flagged) when AP_m(clean) <= 0** (`relative_degradation`).
- **Retained fraction above the uninformative reference** R_m(c) = (AP_m(c) - pi) / (AP_m(clean) - pi), pi = prevalence of the evaluated (or resampled) sample; reported only if AP_m(clean) - pi >= 0.05 in that replicate, otherwise withheld and counted; not clipped (AP below pi is allowed). Secondary/descriptive.
- **Paired difference** D_ab(c) = AP_a(c) - AP_b(c), pair oriented so that a is the model with the higher exploratory development-evaluation clean AP (nested pooled outer-fold AP; fixed before test access; recorded).
- **Paired change contrast** C_ab(c) = D_ab(c) - D_ab(clean) = Delta_b(c) - Delta_a(c). A positive value means a lost less than b.
- **Cross-panel contrasts** (H3): AP(FULL) - AP(NPV) for the same model, condition and the same resampled sessions and mask draws.

## What is reported with every number
Realized missingness (exact counts and denominators) separate from nominal rates; which uncertainty sources the interval reflects; the AP of Dummy and the prevalence of the evaluated sample next to every AP.

## Input validation (all metric functions)
Labels must be binary 0/1 and one-dimensional; scores one-dimensional, finite and of matching length; weights finite, non-negative, matching shape, every row with positive total (zero entries are legitimate bootstrap multiplicities). Violations raise; nothing is silently filled or dropped.
