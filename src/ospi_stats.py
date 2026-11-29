"""Phase 06 deterministic metric and statistical utilities (frozen in Phase 07, pending human approval). No data loaded here.
All resampling operates on stored paired predictions/outcomes; masks are never regenerated."""
import numpy as np
def check_scores(s):
    s = np.asarray(s, dtype=float)
    if s.ndim != 1: raise ValueError("scores must be one-dimensional")
    if not np.isfinite(s).all(): raise ValueError("non-finite or missing predictions are failures, never silently filled")
    return s
def check_labels(y, n=None):
    y = np.asarray(y)
    if y.ndim != 1 or (n is not None and len(y) != n): raise ValueError("labels must be one-dimensional and match the scores")
    if not np.isin(y, (0, 1)).all(): raise ValueError("labels must be binary 0/1")
    return y.astype(float)
def check_weights(W, n):
    """Weights (multiplicities) must be finite, non-negative, shape (B, n) or (n,), and every row must have positive total weight; zero entries are legitimate bootstrap multiplicities."""
    W = np.atleast_2d(np.asarray(W, dtype=float))
    if W.ndim != 2 or W.shape[1] != n: raise ValueError("weights must have shape (B, n) or (n,)")
    if not np.isfinite(W).all() or (W < 0).any(): raise ValueError("weights must be finite and non-negative")
    if (W.sum(axis=1) <= 0).any(): raise ValueError("every weight row needs positive total weight")
    return W
def relative_degradation(ap_clean, ap_c):
    """Delta/AP_clean; undefined (nan, to be counted and flagged) when clean AP is zero or negative; not clipped otherwise."""
    ap_clean = np.asarray(ap_clean, dtype=float); ap_c = np.asarray(ap_c, dtype=float)
    return np.divide(ap_clean - ap_c, ap_clean, out=np.full(np.broadcast(ap_clean, ap_c).shape, np.nan), where=np.broadcast_to(ap_clean, np.broadcast(ap_clean, ap_c).shape) > 0)
def dummy_threshold(dev_scores):
    """Predefined always-positive rule for Dummy (D-0083 era, Phase 06 s.threshold): the threshold is 0.0, independent of any data, so every session with a probability score >= 0 is predicted positive.
    Fold priors and the final-refit prior differ, so a data-derived minimum could leave the refit prior below the threshold; the constant rule cannot. The argument (development-fitted Dummy scores) is only validated (finite, in [0,1]); it never influences the value, and test predictions must never be passed."""
    s = check_scores(dev_scores)
    if s.size and (s.min() < 0 or s.max() > 1): raise ValueError("Dummy scores must be probabilities in [0, 1]")
    return 0.0
def _prep(y, s):
    s = check_scores(s); y = check_labels(y, len(s))
    idx = np.argsort(-s, kind="stable"); ss = s[idx]; end = np.ones(len(ss), dtype=bool); end[:-1] = ss[:-1] != ss[1:]
    return y, idx, end
def average_precision(y, s, w=None):
    """Step-wise AP = sum_k (R_k - R_{k-1}) P_k over distinct score thresholds (no interpolation; ties collapsed). Equals sklearn.metrics.average_precision_score. NOT trapezoidal PR-AUC. nan if a class is absent."""
    y, idx, end = _prep(y, s); w = np.ones(len(y)) if w is None else np.asarray(w, float)
    return float(weighted_ap_batch(y, s, check_weights(w, len(y)))[0])
def weighted_ap_batch(y, s, W):
    """AP of one score vector for each row of the weight matrix W (B x n). Replicates with no positives or no negatives -> nan."""
    y, idx, end = _prep(y, s); W = check_weights(W, len(y)); Ws = W[:, idx]; ys = y[idx]
    ctp = np.cumsum(Ws * ys, axis=1); cw = np.cumsum(Ws, axis=1); P = ctp[:, -1]; N = cw[:, -1] - P
    tp = ctp[:, end]; tot = cw[:, end]; prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0); rec = np.divide(tp, P[:, None], out=np.zeros_like(tp), where=P[:, None] > 0)
    drec = np.diff(rec, axis=1, prepend=0.0); ap = (drec * prec).sum(axis=1); ap[(P <= 0) | (N <= 0)] = np.nan; return ap
def weighted_roc_auc_batch(y, s, W):
    """ROC-AUC (ties count 1/2) for each weight row; nan if a class is absent."""
    s = check_scores(s); y = check_labels(y, len(s)); W = check_weights(W, len(s)); idx = np.argsort(s, kind="stable"); ss = s[idx]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]]); Ws = W[:, idx]; ys = y[idx]
    wp = np.add.reduceat(Ws * ys, starts, axis=1); wn = np.add.reduceat(Ws * (1 - ys), starts, axis=1); Pw = wp.sum(1); Nw = wn.sum(1)
    below = np.cumsum(wn, axis=1) - wn; num = (wp * (below + 0.5 * wn)).sum(1); out = np.full(len(W), np.nan); ok = (Pw > 0) & (Nw > 0); out[ok] = num[ok] / (Pw[ok] * Nw[ok]); return out
def trapezoid_pr_auc(y, s):
    """Trapezoidal area under the precision-recall curve (what AP is NOT); for contrast only."""
    from sklearn.metrics import precision_recall_curve, auc
    p, r, _ = precision_recall_curve(y, check_scores(s)); return float(auc(r, p))
def select_threshold_f1(y, s):
    """Development-only threshold: predict positive if score >= t; maximise F1 over distinct scores; ties -> larger t. Constant scores -> predict all positive."""
    s = check_scores(s); y = check_labels(y, len(s)); idx = np.argsort(-s, kind="stable"); ss = s[idx]; ys = y[idx]
    end = np.r_[ss[:-1] != ss[1:], True]; tp = np.cumsum(ys)[end]; pp = (np.arange(len(ys)) + 1)[end]; P = ys.sum()
    if P == 0: raise ValueError("no positives")
    f1 = 2 * tp / (pp + P); best = np.flatnonzero(f1 == f1.max())[0]; return float(ss[end][best])          # first max = largest threshold
def threshold_metrics_batch(y, s, t, W):
    """Precision, recall, F1, balanced accuracy, accuracy at a FIXED threshold for each weight row. Undefined precision (no predicted positives) -> 0 and flagged; undefined recall/specificity (class absent) -> nan."""
    s = check_scores(s); y = check_labels(y, len(s)); pred = (s >= t).astype(float); W = check_weights(W, len(s))
    TP = W @ (y * pred); FP = W @ ((1 - y) * pred); FN = W @ (y * (1 - pred)); TN = W @ ((1 - y) * (1 - pred)); d = lambda a, b: np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
    prec_undef = (TP + FP) <= 0; prec = np.where(prec_undef, 0.0, d(TP, TP + FP)); rec = d(TP, TP + FN); spec = d(TN, TN + FP)
    f1 = np.where((2 * TP + FP + FN) > 0, 2 * TP / np.maximum(2 * TP + FP + FN, 1e-300), 0.0)
    return {"precision": prec, "precision_undefined": prec_undef, "recall": rec, "f1": f1, "balanced_accuracy": (rec + spec) / 2, "accuracy": (TP + TN) / (TP + FP + FN + TN)}
def group_bootstrap_weights(group_ids, B, seed):
    """B x n multiplicity matrix from resampling duplicate-groups with replacement (a group's rows share its multiplicity). Same matrix is reused for every model, condition and panel (pairing)."""
    g, inv = np.unique(np.asarray(group_ids), return_inverse=True); G = len(g)
    counts = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, 6001, int(seed)]))).multinomial(G, np.full(G, 1.0 / G), size=B).astype(np.float64)
    return counts[:, inv]
def draw_resample(B, n_draws, seed):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, 6002, int(seed)]))).integers(0, n_draws, size=(B, n_draws))
def condition_ap(y, scores, W, draw_idx=None, mode="two_way"):
    """Registered statistic: AP per mask draw, then the mean over draws. scores: (n,) for deterministic conditions or (D, n) for random masking.
    mode: 'two_way' (sessions via W and draws via draw_idx resampled jointly), 'session_only' (masks fixed), returns (point_estimate, replicates)."""
    sc = np.asarray(scores, float)
    if sc.ndim == 1: return float(weighted_ap_batch(y, sc, np.ones((1, len(y))))[0]), weighted_ap_batch(y, sc, W)
    A = np.column_stack([weighted_ap_batch(y, sc[d], W) for d in range(sc.shape[0])]); a0 = np.array([weighted_ap_batch(y, sc[d], np.ones((1, len(y))))[0] for d in range(sc.shape[0])])
    if mode == "session_only" or draw_idx is None: return float(a0.mean()), A.mean(axis=1)
    return float(a0.mean()), np.take_along_axis(A, draw_idx, axis=1).mean(axis=1)
def marginal_ci(theta_boot, alpha=0.05):
    lo, hi = np.nanquantile(theta_boot, [alpha / 2, 1 - alpha / 2], axis=0); return lo, hi
class BootstrapFailure(ValueError):
    """Registered failure: too few valid bootstrap replicates."""
def check_replicates(n_valid, n_total, min_frac=0.95, min_abs=1000, strict_abs=True):
    """Registered rules: any dropped replicate -> UserWarning (counted by the caller and reported); valid fraction < min_frac, or (strict_abs) fewer than min_abs valid replicates -> BootstrapFailure (analysis stops, no interval is reported)."""
    import warnings
    if n_total <= 0 or n_valid < min_frac * n_total or (strict_abs and n_valid < min_abs): raise BootstrapFailure(f"valid replicates {n_valid}/{n_total} below registered minimum (fraction {min_frac}, absolute {min_abs if strict_abs else 'n/a'})")
    if n_valid < n_total: warnings.warn(f"{n_total - n_valid} of {n_total} bootstrap replicates dropped (non-finite)", UserWarning)
def max_t_intervals(theta_hat, theta_boot, alpha, min_frac=0.95, min_abs=1000):
    """Simultaneous (family-wise) intervals by the single-step max-|t| bootstrap: theta_hat +/- c*se with c the (1-alpha) quantile of max_k |theta*_k - theta_hat_k| / se_k. Zero-variance contrasts get zero width. Replicates with nan in any contrast are dropped; dropping any replicate warns and falling below the registered minimum (check_replicates) raises BootstrapFailure."""
    th = np.atleast_1d(theta_hat); TB = np.atleast_2d(theta_boot); n_tot = len(TB); TB = TB[~np.isnan(TB).any(axis=1)]; check_replicates(len(TB), n_tot, min_frac, min_abs, strict_abs=min_abs is not None); se = TB.std(axis=0, ddof=1); ok = se > 1e-12
    if not ok.any(): return th.copy(), th.copy(), 0.0, se, len(TB)
    t = np.abs(TB[:, ok] - th[ok]) / se[ok]; c = float(np.quantile(t.max(axis=1), 1 - alpha)); se = np.where(ok, se, 0.0); lo = th - c * se; hi = th + c * se; return lo, hi, c, se, len(TB)
def within(lo, hi, delta): return (lo > -delta) & (hi < delta)
def interval_class(lo, hi, delta):
    """Direction and practical magnitude of a simultaneous interval for a difference oriented so that positive agrees with the reference ordering.
    meaningful_pos: lo > delta | resolved_pos_uncertain: lo > 0 but not meaningful and not negligible | negligible_pos: 0 < lo and hi < delta (entire interval inside the positive part of the margin)
    equivalent: interval inside (-delta, delta) and containing 0 | unresolved: contains 0, not inside the margin | negligible_neg / resolved_neg_uncertain / meaningful_neg: mirror images."""
    if lo > delta: return "meaningful_pos"
    if lo > 0: return "negligible_pos" if hi < delta else "resolved_pos_uncertain"
    if hi < -delta: return "meaningful_neg"
    if hi < 0: return "negligible_neg" if lo > -delta else "resolved_neg_uncertain"
    return "equivalent" if (lo > -delta and hi < delta) else "unresolved"
def classify_h1_cell(clean, cond, change, delta):
    """clean, cond, change: (lo, hi) simultaneous intervals for D_ab(clean), D_ab(c), C_ab(c)=D_ab(c)-D_ab(clean); pair oriented so the development-evaluation ordering is a >= b.
    A pair is ELIGIBLE for persistence/reversal claims only if its clean ordering is resolved positive (meaningful or uncertain magnitude). Otherwise: no_claim:<class> (unresolved, equivalent, negligible_pos) or clean_not_confirmed:<class> (resolved opposite to the development orientation).
    Eligible cells: persisted_meaningful | persisted_uncertain_magnitude | persisted_negligible | equivalent_at_c | ordering_unresolved_at_c | reversed_credible_{meaningful,negligible,uncertain_magnitude} (needs change contrast resolved negative) | opposite_sign_change_unresolved."""
    cc = interval_class(*clean, delta)
    if cc in ("meaningful_neg", "resolved_neg_uncertain"): return "clean_not_confirmed:" + cc
    if cc not in ("meaningful_pos", "resolved_pos_uncertain"): return "no_claim:" + cc
    dc = interval_class(*cond, delta)
    if dc == "meaningful_pos": return "persisted_meaningful"
    if dc == "resolved_pos_uncertain": return "persisted_uncertain_magnitude"
    if dc == "negligible_pos": return "persisted_negligible"
    if dc == "equivalent": return "equivalent_at_c"
    if dc == "unresolved": return "ordering_unresolved_at_c"
    if change[1] < 0: return "reversed_credible_" + {"meaningful_neg": "meaningful", "negligible_neg": "negligible", "resolved_neg_uncertain": "uncertain_magnitude"}[dc]
    return "opposite_sign_change_unresolved"
def h1_verdict(cells, n_pairs=3, n_conditions=4):  # defaults = the registered 3 pairs x 4 primary conditions; smaller grids are for unit tests only
    """cells keyed (pair_index, condition_index). Returns a dict with status and scope.
    A pair is eligible only if ALL its cells carry an eligible clean class (the clean class is constant per pair; inconsistent input raises).
    status: falsified (a credible reversal of meaningful or uncertain magnitude) > contradictory (a pair resolved opposite to its development orientation) > inconclusive (no eligible pair)
    > supported (every eligible cell persisted_meaningful) > supported_direction_only (every eligible cell resolved positive, some magnitude uncertain, none negligible) > not_supported (anything else,
    including reversals that are credible in direction but practically negligible, listed in `negligible_reversals`).
    scope: cells must be exactly n_pairs x n_conditions (3 x 4, no missing or extra cell, else ValueError); complete_ordering only if ALL n_pairs pairs are eligible; otherwise resolved_pairs_only. Excluded pairs are listed with their clean class: they are never evidence for persistence."""
    lab = dict(cells); expected = {(p, k) for p in range(n_pairs) for k in range(n_conditions)}
    if set(lab) != expected: raise ValueError(f"h1_verdict needs exactly the registered {n_pairs} pairs x {n_conditions} primary conditions; missing {sorted(expected - set(lab))}, unexpected {sorted(set(lab) - expected)}")
    pairs = sorted({k[0] for k in lab}); excluded = {}; eligible = []; clean_bad = False
    for p in pairs:
        vs = [v for k, v in lab.items() if k[0] == p]; ex = [v.startswith("no_claim") or v.startswith("clean_not_confirmed") for v in vs]
        if any(ex) and not all(ex): raise ValueError(f"pair {p}: eligibility must be the same in every condition (clean class is constant per pair)")
        if all(ex):
            excluded[p] = vs[0]; clean_bad |= vs[0].startswith("clean_not_confirmed")
        else: eligible += vs
    rev = [v for v in eligible if v.startswith("reversed_credible")]; rev_big = [v for v in rev if not v.endswith("_negligible")]
    out = {"scope": "complete_ordering" if (len(pairs) == n_pairs and not excluded) else "resolved_pairs_only", "n_eligible_pairs": len(pairs) - len(excluded), "excluded_pairs": excluded,
           "reversal_magnitudes": sorted({v.split("_", 2)[2] for v in rev}), "negligible_reversals": sum(v.endswith("_negligible") for v in rev)}
    if rev_big: out["status"] = "falsified"
    elif clean_bad: out["status"] = "contradictory"
    elif not eligible: out["status"] = "inconclusive"
    elif rev: out["status"] = "not_supported"
    elif all(v == "persisted_meaningful" for v in eligible): out["status"] = "supported"
    elif all(v in ("persisted_meaningful", "persisted_uncertain_magnitude") for v in eligible): out["status"] = "supported_direction_only"
    else: out["status"] = "not_supported"
    return out
def h1_analysis(d_clean_hat, d_clean_boot, d_cond_hat, d_cond_boot, delta_eq, alpha=0.05, min_valid_abs=1000, n_pairs=3, n_conditions=4):
    """Assemble the three confirmatory H1 families from stored paired statistics and classify every (pair, condition) cell.
    d_clean_hat (P,), d_clean_boot (B,P); d_cond_hat (P,K), d_cond_boot (B,P,K); pairs oriented by development evaluation. Family A = clean differences (P), B = corrupted differences (P*K), C = change contrasts (P*K);
    max-t within each family at alpha/3. Returns (cells, intervals, critical values, number of valid replicates per family). Shapes and finiteness are validated."""
    d_clean_hat = np.asarray(d_clean_hat, float); d_cond_hat = np.asarray(d_cond_hat, float); d_clean_boot = np.asarray(d_clean_boot, float); d_cond_boot = np.asarray(d_cond_boot, float)
    P = len(d_clean_hat); K = d_cond_hat.shape[1]; a = alpha / 3
    if d_cond_hat.ndim != 2 or P != n_pairs or K != n_conditions: raise ValueError(f"registered H1 design is {n_pairs} pairs x {n_conditions} primary conditions, got {P} x {K}")
    if d_clean_boot.shape[1:] != (P,) or d_cond_hat.shape != (P, K) or d_cond_boot.shape[1:] != (P, K) or d_clean_boot.shape[0] != d_cond_boot.shape[0]: raise ValueError("inconsistent shapes")
    if not (np.isfinite(d_clean_hat).all() and np.isfinite(d_cond_hat).all()): raise ValueError("point estimates must be finite")
    loA, hiA, cA, _, nA = max_t_intervals(d_clean_hat, d_clean_boot, a, min_abs=min_valid_abs)
    loB, hiB, cB, _, nB = max_t_intervals(d_cond_hat.reshape(-1), d_cond_boot.reshape(d_cond_boot.shape[0], -1), a, min_abs=min_valid_abs)
    chat = d_cond_hat - d_clean_hat[:, None]; cboot = d_cond_boot - d_clean_boot[:, :, None]
    loC, hiC, cC, _, nC = max_t_intervals(chat.reshape(-1), cboot.reshape(cboot.shape[0], -1), a, min_abs=min_valid_abs)
    cells = {}
    for p in range(P):
        for k in range(K):
            j = p * K + k; cells[(p, k)] = classify_h1_cell((loA[p], hiA[p]), (loB[j], hiB[j]), (loC[j], hiC[j]), delta_eq)
    return cells, {"A": (loA, hiA), "B": (loB.reshape(P, K), hiB.reshape(P, K)), "C": (loC.reshape(P, K), hiC.reshape(P, K))}, {"A": cA, "B": cB, "C": cC}, {"A": nA, "B": nB, "C": nC}
def h3c_analysis(dN_hat, dN_boot, dF_hat, dF_boot, delta_eq, alpha=0.05, min_valid_abs=1000):
    """H3c family (secondary): for each pair p and condition k (clean + 4 primary conditions), the panel-specific differences D_ab(NPV,c) and D_ab(FULL,c) (pair oriented by the NPV development ordering) and their panel contrast D(FULL)-D(NPV):
    3 x 3 x 5 = 45 simultaneous intervals at alpha (max-t). A cell is 'panel_dependent_ordering' only if BOTH panel-specific intervals are resolved with opposite signs; 'panels_equivalent' if the panel contrast lies inside (-delta, delta). Shapes: hats (P,K), boots (B,P,K)."""
    P, K = np.asarray(dN_hat).shape; th = np.concatenate([np.ravel(dN_hat), np.ravel(dF_hat), np.ravel(np.asarray(dF_hat) - np.asarray(dN_hat))])
    TB = np.concatenate([np.asarray(dN_boot).reshape(len(dN_boot), -1), np.asarray(dF_boot).reshape(len(dF_boot), -1), (np.asarray(dF_boot) - np.asarray(dN_boot)).reshape(len(dF_boot), -1)], axis=1)
    lo, hi, c, se, nb = max_t_intervals(th, TB, alpha, min_abs=min_valid_abs); m = P * K; res = {}
    for p in range(P):
        for k in range(K):
            j = p * K + k; nl, nh, fl, fh, dl, dh = lo[j], hi[j], lo[m + j], hi[m + j], lo[2 * m + j], hi[2 * m + j]
            if (nl > 0 and fh < 0) or (nh < 0 and fl > 0): res[(p, k)] = "panel_dependent_ordering"
            elif dl > -delta_eq and dh < delta_eq: res[(p, k)] = "panels_equivalent"
            elif (nl > 0 and fl > 0) or (nh < 0 and fh < 0): res[(p, k)] = "same_resolved_sign"
            else: res[(p, k)] = "unresolved"
    sh = (P, K); ends = {"npv_hat": th[:m].reshape(sh), "npv_lo": lo[:m].reshape(sh), "npv_hi": hi[:m].reshape(sh), "full_hat": th[m:2 * m].reshape(sh), "full_lo": lo[m:2 * m].reshape(sh), "full_hi": hi[m:2 * m].reshape(sh),
            "contrast_hat": th[2 * m:].reshape(sh), "contrast_lo": lo[2 * m:].reshape(sh), "contrast_hi": hi[2 * m:].reshape(sh)}
    return res, {"n_intervals": len(th), "critical": c, "n_valid_replicates": nb, "endpoints": ends}
