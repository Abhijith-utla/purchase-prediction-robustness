"""Phase 09 LOCKED analysis (statistics, label alignment, prediction loading): the code that computes every registered number. NOT amendable after the commitment (see ospi_final.ALLOWED_AMEND). Read by the scorer, which is the ONLY caller that supplies labels. Run by the custodian (vault mounted). Calculates every registered metric, interval, classification and table from the COMMITTED predictions with frozen methods.
Writes aggregate results only: no per-row labels, no label-bearing file, no plaintext labelled test copy. Registered seeds: weights_seed = draw_seed = 1 (streams 6001/6002 are embedded in ospi_stats)."""
import json, os, time
import numpy as np, pandas as pd
import ospi_final as F, ospi_pipeline as PL, ospi_stats as S, ospi_dev as D, ospi_runner as R
LEARNED = F.LEARNED; PANELS = F.PANELS; LEVELS = ["0.05", "0.10", "0.20", "0.40"]; GROUPS = {"NPV": ["counts", "durations", "analytics_bounce_exit"], "FULL": ["counts", "durations", "analytics_bounce_exit", "pagevalues"]}
PRIMARY = ["rand:0.20", "group:counts", "group:durations", "group:analytics_bounce_exit"]; SEM_GROUP_K = {"counts": 3, "durations": 3, "analytics_bounce_exit": 2, "pagevalues": 1}
def eid(pn, m, tr, cond): return f"FIN.{pn}.{m}.{tr}.{F.slug(cond)}"
def read_labels(path, lock, ids):
    """Verify the label-file hash, schema, ids and values; align by immutable row id. Raw labels exist only in memory."""
    if F.sha_file(path) != lock["dataset"]["vault_test_labels_sha256"]: raise RuntimeError("label file hash differs from the registered split")
    df = pd.read_csv(path, dtype=str)
    if list(df.columns) != ["row_id", "Revenue"]: raise RuntimeError("unexpected label schema")
    df["row_id"] = df["row_id"].astype(int)
    if df.row_id.duplicated().any() or set(df.row_id) != set(ids) or len(df) != len(ids): raise RuntimeError("label row ids are missing, duplicated or unexpected")
    if not set(df.Revenue.unique()) <= {"TRUE", "FALSE"}: raise RuntimeError("unexpected label values")
    y = (df.set_index("row_id").loc[ids, "Revenue"] == "TRUE").astype(int).values; del df
    if y.sum() == 0 or y.sum() == len(y): raise RuntimeError("single-class test labels")
    return y
def load_predictions(cfg, ids):
    P = {}
    for r in F.fin_rows(cfg):
        z = D.load_npz(os.path.join(cfg.root, r["artifact"]))
        if not np.array_equal(z["row_id"], ids) or z["score"].shape != (len(ids),) or not np.isfinite(z["score"]).all(): raise RuntimeError(f"prediction artifact invalid or misaligned: {r['exp_id']}")
        P[r["exp_id"]] = z["score"]
    return P
def f4(v, k=4): return "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else ("%." + str(k) + "f") % v
FLAGS = []; MIN = {"frac": 0.95, "abs": 1000}
def ci(b, tag=""):
    """Marginal percentile interval over finite replicates. The number of valid replicates is checked against the registered minimum; a shortfall is FLAGGED in the output (these intervals are descriptive; the registered max-t families raise BootstrapFailure instead)."""
    b = np.asarray(b, float); nv = int(np.isfinite(b).sum())
    if nv < MIN["frac"] * b.size or nv < min(MIN["abs"], b.size): FLAGS.append({"interval": tag, "valid_replicates": nv, "total": int(b.size)})
    lo, hi = np.nanquantile(b, [0.025, 0.975]); return float(lo), float(hi)
def classify_margin(lo, hi, d):
    """Referring to a meaningful effect of size d for a difference whose positive side is the claimed direction."""
    if lo > d: return "supported_meaningful"
    if hi < d: return "upper_below_margin" + ("_no_meaningful_gap" if lo > -d else "")
    return "inconclusive"
def score_all(cfg, lock, y, X, ids, B=None, log=print):
    FLAGS.clear(); st = lock["analysis"]; MIN["frac"] = st["min_valid_fraction"]; MIN["abs"] = st["min_valid_absolute"]; B = B or st["B"]
    if B != st["B"]: raise RuntimeError("the registered bootstrap size is fixed")
    meta = pd.read_csv(cfg.split_manifest); grp = meta.set_index("row_id").loc[ids, "group_id"].values; stc = F.jload(os.path.join(cfg.code_root, "configs/phase06_statistics.json"))["resampling"]
    W = S.group_bootstrap_weights(grp, B, stc["weights_seed"]); idx = S.draw_resample(B, st["n_mask_draws"], stc["draw_seed"]); P = load_predictions(cfg, ids); n = len(y); pi = float(y.mean()); out = {"n_test": int(n), "prevalence": pi, "B": B, "n_groups": int(len(np.unique(grp)))}
    dN, dP = st["margins"]["delta_eq_pairwise_AP"], st["margins"]["delta_P_pagevalues_meaningful_effect"]; dD = st["margins"]["delta_D_differential_degradation"]
    def vec(pn, m, tr, c):
        if c.startswith("rand:") and c.count(":") == 1: return np.stack([P[eid(pn, m, tr, f"{c}:s{k:02d}")] for k in range(st["n_mask_draws"])])
        return P[eid(pn, m, tr, c)]
    def hat(v): return float(np.mean([S.average_precision(y, d) for d in v])) if v.ndim == 2 else float(S.average_precision(y, v))
    AP = {}
    def apb(pn, m, tr, c):
        k = (pn, m, tr, c)
        if k not in AP: v = vec(pn, m, tr, c); AP[k] = S.condition_ap(y, v, W, idx if v.ndim == 2 else None)
        return AP[k]
    conds = lambda pn: ["clean"] + [f"rand:{l}" for l in LEVELS] + [f"group:{g}" for g in GROUPS[pn]]; models = ["dummy"] + LEARNED
    log("bootstrap: base treatment"); t0 = time.time()
    for pn in PANELS:
        for m in models:
            for c in conds(pn): apb(pn, m, "base", c)
    log(f"  done in {time.time() - t0:.0f}s")
    # ---- clean benchmark and curves
    out["ap"] = {f"{pn}|{m}|{c}": {"hat": AP[(pn, m, "base", c)][0], "ci95": ci(AP[(pn, m, "base", c)][1], f"ap {pn}|{m}|{c}")} for (pn, m, tr, c) in AP if tr == "base"}
    # ---- H0
    h0 = {}
    for pn in PANELS:
        th = np.array([AP[(pn, m, "base", "clean")][0] - AP[(pn, "dummy", "base", "clean")][0] for m in LEARNED]); tb = np.column_stack([AP[(pn, m, "base", "clean")][1] - AP[(pn, "dummy", "base", "clean")][1] for m in LEARNED])
        lo, hi, c, se, nv = S.max_t_intervals(th, tb, 0.05, st["min_valid_fraction"], st["min_valid_absolute"]); h0[pn] = {m: {"hat": float(th[i]), "lo": float(lo[i]), "hi": float(hi[i]), "beats_dummy": bool(lo[i] > 0)} for i, m in enumerate(LEARNED)}
    out["H0"] = h0
    # ---- H1 / H2 / H3c
    pairs = [tuple(p) for p in lock["orientation"]["pairs"]]; PC = PRIMARY
    dcl = np.array([AP[("NPV", a, "base", "clean")][0] - AP[("NPV", b, "base", "clean")][0] for a, b in pairs]); dclb = np.column_stack([AP[("NPV", a, "base", "clean")][1] - AP[("NPV", b, "base", "clean")][1] for a, b in pairs])
    dc = np.array([[AP[("NPV", a, "base", c)][0] - AP[("NPV", b, "base", c)][0] for c in PC] for a, b in pairs]); dcb = np.stack([np.column_stack([AP[("NPV", a, "base", c)][1] - AP[("NPV", b, "base", c)][1] for c in PC]) for a, b in pairs], axis=1)
    cells, ints, crit, nv = S.h1_analysis(dcl, dclb, dc, dcb, dN, min_valid_abs=st["min_valid_absolute"], n_pairs=len(pairs), n_conditions=len(PC)); verdict = S.h1_verdict(cells, n_pairs=len(pairs), n_conditions=len(PC))
    out["H1"] = {"pairs_oriented_a_ge_b_by_development": [list(p) for p in pairs], "conditions": PC, "critical": crit, "n_valid_replicates": nv, "A_clean": {"hat": dcl.tolist(), "lo": ints["A"][0].tolist(), "hi": ints["A"][1].tolist()}, "B_corrupted": {"hat": dc.tolist(), "lo": ints["B"][0].tolist(), "hi": ints["B"][1].tolist()},
                 "C_change": {"hat": (dc - dcl[:, None]).tolist(), "lo": ints["C"][0].tolist(), "hi": ints["C"][1].tolist()}, "cells": {f"{pairs[p][0]}>{pairs[p][1]}|{PC[k]}": cells[(p, k)] for p in range(len(pairs)) for k in range(len(PC))}, "verdict": verdict}
    chat = dc - dcl[:, None]; cboot = dcb - dclb[:, :, None]; lo, hi, c2, _, nv2 = S.max_t_intervals(-chat.reshape(-1), -cboot.reshape(cboot.shape[0], -1), 0.05, st["min_valid_fraction"], st["min_valid_absolute"]); h2c = {}
    for p in range(len(pairs)):
        for k in range(len(PC)): j = p * len(PC) + k; h2c[f"{pairs[p][0]}>{pairs[p][1]}|{PC[k]}"] = {"hat": float(-chat[p, k]), "lo": float(lo[j]), "hi": float(hi[j]), "class": S.interval_class(float(lo[j]), float(hi[j]), dD)}
    beyond = [k for k, v in h2c.items() if v["lo"] > dD or v["hi"] < -dD]; inside = all(v["lo"] > -dD and v["hi"] < dD for v in h2c.values())
    out["H2"] = {"definition": "contrast = -C_ab(c) = Delta_a(c) - Delta_b(c) (absolute AP loss of a minus that of b); positive = a lost MORE than b; negative = a lost less", "delta_D": dD, "cells": h2c, "critical": float(c2), "n_valid_replicates": nv2, "outcome": ("meaningful_difference_in_degradation: " + ", ".join(beyond)) if beyond else ("equivalent_degradation_established" if inside else "inconclusive")}
    K5 = ["clean"] + PC; dNh = np.array([[AP[("NPV", a, "base", c)][0] - AP[("NPV", b, "base", c)][0] for c in K5] for a, b in pairs]); dNb = np.stack([np.column_stack([AP[("NPV", a, "base", c)][1] - AP[("NPV", b, "base", c)][1] for c in K5]) for a, b in pairs], axis=1)
    dFh = np.array([[AP[("FULL", a, "base", c)][0] - AP[("FULL", b, "base", c)][0] for c in K5] for a, b in pairs]); dFb = np.stack([np.column_stack([AP[("FULL", a, "base", c)][1] - AP[("FULL", b, "base", c)][1] for c in K5]) for a, b in pairs], axis=1)
    r3, i3 = S.h3c_analysis(dNh, dNb, dFh, dFb, dN, min_valid_abs=st["min_valid_absolute"]); e = i3["endpoints"]
    out["H3c"] = {"conditions": K5, "pairs": [list(p) for p in pairs], "n_intervals": i3["n_intervals"], "critical": float(i3["critical"]), "n_valid_replicates": int(i3["n_valid_replicates"]), "cells": {f"{pairs[p][0]}>{pairs[p][1]}|{K5[k]}": {"class": r3[(p, k)], **{kk: float(e[kk][p, k]) for kk in e}} for p in range(len(pairs)) for k in range(len(K5))}}
    # ---- H3a / H3b
    def fam(th, tb): lo, hi, c, se, nv = S.max_t_intervals(th, tb, 0.05, st["min_valid_fraction"], st["min_valid_absolute"]); return lo, hi, float(c), int(nv)
    a_h = np.array([AP[("FULL", m, "base", "clean")][0] - AP[("NPV", m, "base", "clean")][0] for m in LEARNED]); a_b = np.column_stack([AP[("FULL", m, "base", "clean")][1] - AP[("NPV", m, "base", "clean")][1] for m in LEARNED]); lo, hi, c, nv = fam(a_h, a_b)
    out["H3a"] = {"delta_P": dP, "critical": c, "n_valid_replicates": nv, "cells": {m: {"hat": float(a_h[i]), "lo": float(lo[i]), "hi": float(hi[i]), "class": classify_margin(float(lo[i]), float(hi[i]), dP)} for i, m in enumerate(LEARNED)}}
    b_h = np.array([AP[("NPV", m, "base", "clean")][0] - AP[("FULL", m, "base", "group:pagevalues")][0] for m in LEARNED]); b_b = np.column_stack([AP[("NPV", m, "base", "clean")][1] - AP[("FULL", m, "base", "group:pagevalues")][1] for m in LEARNED]); lo, hi, c, nv = fam(b_h, b_b)
    out["H3b"] = {"delta_P": dP, "note": "pipeline contrast (different fitted pipelines), not a pure mask effect", "critical": c, "n_valid_replicates": nv, "cells": {m: {"hat": float(b_h[i]), "lo": float(lo[i]), "hi": float(hi[i]), "class": classify_margin(float(lo[i]), float(hi[i]), dP)} for i, m in enumerate(LEARNED)}}
    # ---- degradation and retained fraction (descriptive, marginal percentile intervals)
    deg = {}
    for pn in PANELS:
        for m in LEARNED:
            cb, ch = AP[(pn, m, "base", "clean")][1], AP[(pn, m, "base", "clean")][0]
            for c in conds(pn)[1:]:
                h, b = AP[(pn, m, "base", c)]; rel = S.relative_degradation(cb, b); pib = (W @ y) / W.sum(1); okr = (cb - pib) >= 0.05; ret = np.where(okr, (b - pib) / np.where(okr, cb - pib, 1.0), np.nan)
                rf_ = (h - pi) / (ch - pi) if (ch - pi) >= 0.05 else None
                deg[f"{pn}|{m}|{c}"] = {"retained_fraction": rf_, "retained_ci95": ci(ret[okr], f"retained {pn}|{m}|{c}") if okr.any() else None, "retained_withheld_replicates": int((~okr).sum()), "abs": ch - h, "abs_ci95": ci(cb - b, f"abs_degradation {pn}|{m}|{c}"), "rel": float(S.relative_degradation(ch, h)), "rel_ci95": ci(rel[np.isfinite(rel)]) if np.isfinite(rel).any() else None, "rel_undefined_replicates": int((~np.isfinite(rel)).sum())}
    out["degradation"] = deg; out["validity_flags"] = FLAGS
    # ---- secondary metrics at the frozen thresholds (session-only intervals; per-draw metrics averaged over draws)
    Wall = np.vstack([np.ones((1, n)), W]); sec = {}; MET = ("precision", "recall", "f1", "balanced_accuracy", "accuracy")
    def secondary(pn, m, c, t):
        v = vec(pn, m, "base", c); vs = v if v.ndim == 2 else v[None]; acc = {k: [] for k in ("roc_auc",) + MET}; und = []
        for d in vs:
            acc["roc_auc"].append(S.weighted_roc_auc_batch(y, d, Wall)); tm = S.threshold_metrics_batch(y, d, t, Wall); und.append(tm["precision_undefined"])
            for k in MET: acc[k].append(tm[k])
        r = {k: {"hat": float(np.mean([a[0] for a in v_])), "ci95": ci(np.mean([a[1:] for a in v_], axis=0), f"sec {pn}|{m}|{c}|{k}")} for k, v_ in acc.items()}
        u = np.array(und); r["precision_undefined"] = {"point_estimate_undefined_in_any_draw": bool(u[:, 0].any()), "undefined_replicate_fraction": float(u[:, 1:].mean())}; return r
    for pn in PANELS:
        for m in LEARNED:
            t = lock["thresholds"][f"{pn}|{m}"]["threshold"]
            for c in ["clean"] + [f"rand:{l}" for l in LEVELS] + [f"group:{g}" for g in GROUPS[pn]]: sec[f"{pn}|{m}|{c}"] = secondary(pn, m, c, t)
    for pn in PANELS: sec[f"{pn}|dummy|clean"] = secondary(pn, "dummy", "clean", lock["thresholds"][f"{pn}|dummy"]["threshold"])
    out["secondary_metrics_at_frozen_threshold"] = sec
    # ---- random masking: primary two-way interval is in out["ap"]; registered diagnostics = session-only (masks fixed) and mask-only (sessions fixed)
    rmd = {}; A0 = {}
    for pn in PANELS:
        for m in models:
            for l in LEVELS:
                v = vec(pn, m, "base", f"rand:{l}"); a0 = np.array([S.average_precision(y, d) for d in v]); A0[(pn, m, l)] = a0; so = S.condition_ap(y, v, W, None, mode="session_only")[1]; mo = a0[idx].mean(axis=1); tw = AP[(pn, m, "base", f"rand:{l}")][1]
                rmd[f"{pn}|{m}|rand:{l}"] = {"hat": float(a0.mean()), "two_way_ci95": ci(tw, f"two_way {pn}|{m}|{l}"), "session_only_ci95": ci(so, f"session_only {pn}|{m}|{l}"), "mask_only_ci95": ci(mo, f"mask_only {pn}|{m}|{l}"), "per_draw_min_max": [float(a0.min()), float(a0.max())]}
    for a, b in pairs:
        va, vb = vec("NPV", a, "base", "rand:0.20"), vec("NPV", b, "base", "rand:0.20"); so = S.condition_ap(y, va, W, None, mode="session_only")[1] - S.condition_ap(y, vb, W, None, mode="session_only")[1]; mo = (A0[("NPV", a, "0.20")] - A0[("NPV", b, "0.20")])[idx].mean(axis=1)
        rmd[f"H1_D|{a}>{b}|rand:0.20"] = {"hat": float((A0[("NPV", a, "0.20")] - A0[("NPV", b, "0.20")]).mean()), "session_only_ci95": ci(so, f"H1 session_only {a}>{b}"), "mask_only_ci95": ci(mo, f"H1 mask_only {a}>{b}")}
    out["random_masking_diagnostics"] = rmd
    # ---- S1 / S2 appendix (paired difference to the primary pipeline for clean + primary conditions)
    app = {}
    for tr, ms in (("s1", ["rf", "xgb"]), ("s2", LEARNED)):
        for pn in PANELS:
            for m in ms:
                for c in conds(pn):
                    v = vec(pn, m, tr, c); d = {"ap_hat": hat(v), "primary_ap_hat": AP[(pn, m, "base", c)][0]}
                    if c == "clean" or c in PRIMARY or c.startswith("group:"):
                        h_, b_ = apb(pn, m, tr, c); db = b_ - AP[(pn, m, "base", c)][1]; d.update({"diff_to_primary": h_ - AP[(pn, m, "base", c)][0], "diff_ci95": ci(db, f"{tr} diff {pn}|{m}|{c}")})
                    app[f"{tr}|{pn}|{m}|{c}"] = d
    out["S1_S2"] = app
    # ---- O1 descriptive percentiles
    o1 = {}
    for pn in PANELS:
        for m in LEARNED:
            for k in (3, 2, 1):
                aps = [float(S.average_precision(y, P[r["exp_id"]])) for r in F.fin_rows(cfg) if r["panel"] == pn and r["model"] == m and r["condition_id"].startswith(f"subset:k{k}:")]
                if not aps: continue
                aps = np.array(aps); o1[f"{pn}|{m}|k{k}"] = {"n_subsets": int(len(aps)), "mean": float(aps.mean()), "min": float(aps.min()), "max": float(aps.max()), "quantiles_05_50_95": np.quantile(aps, [0.05, 0.5, 0.95]).tolist()}
                for g, gk in SEM_GROUP_K.items():
                    if gk == k and g in GROUPS[pn]: gap = AP[(pn, m, "base", f"group:{g}")][0]; o1[f"{pn}|{m}|k{k}"][f"group_{g}_ap"] = gap; o1[f"{pn}|{m}|k{k}"][f"group_{g}_pct_subsets_with_ap_le_group"] = float((aps <= gap).mean())
    out["O1"] = o1
    # ---- error analysis (D-0086): descriptive slices at the frozen thresholds, clean base predictions
    cut = st["dev_productrelated_tercile_cutoffs"]; pr = X["ProductRelated"].values
    sl = {"VisitorType=" + v: (X["VisitorType"].values == v) for v in sorted(X["VisitorType"].unique())}; sl.update({"Weekend=" + v: (X["Weekend"].values == v) for v in sorted(X["Weekend"].unique())}); sl["SpecialDay>0"] = X["SpecialDay"].values > 0
    sl.update({"ProductRelated_T1": pr <= cut[0], "ProductRelated_T2": (pr > cut[0]) & (pr <= cut[1]), "ProductRelated_T3": pr > cut[1]}); ea = {}
    for pn in PANELS:
        ss = dict(sl)
        if pn == "FULL": ss["PageValues==0"] = X["PageValues"].values == 0; ss["PageValues>0"] = X["PageValues"].values > 0
        for m in LEARNED:
            s = P[eid(pn, m, "base", "clean")]; t = lock["thresholds"][f"{pn}|{m}"]["threshold"]
            for name, mk in ss.items():
                ns = int(mk.sum()); rec = {"n": ns, "prevalence": float(y[mk].mean()) if ns else None}; Wb = W * mk[None].astype(float); Wb = Wb[Wb.sum(1) > 0]; hat_w = mk.astype(float)[None]
                if ns and 0 < y[mk].sum() < ns:
                    rec["ap"] = float(S.weighted_ap_batch(y, s, hat_w)[0]); b = S.weighted_ap_batch(y, s, Wb); rec["ap_ci95"] = ci(b, f"slice {pn}|{m}|{name}") if np.isfinite(b).sum() > 0.5 * B else None; rec["ap_valid_replicates"] = int(np.isfinite(b).sum())
                if ns: tm = S.threshold_metrics_batch(y, s, t, hat_w); rec["recall"] = float(tm["recall"][0]); rec["precision"] = float(tm["precision"][0])
                else: rec["recall"] = rec["precision"] = None
                ea[f"{pn}|{m}|{name}"] = rec
    out["error_analysis_slices"] = ea; rk = {}
    from scipy.stats import spearmanr
    for pn in PANELS:
        for m in LEARNED:
            c0 = P[eid(pn, m, "base", "clean")]; top = c0 >= np.quantile(c0, 0.9)
            for g in GROUPS[pn]:
                s = P[eid(pn, m, "base", f"group:{g}")]; ctop = s >= np.quantile(s, 0.9); rk[f"{pn}|{m}|group:{g}"] = {"spearman_clean_vs_outage": float(spearmanr(c0, s).correlation) if np.std(s) > 0 else None, "top10pct_retained": float((top & ctop).sum() / max(top.sum(), 1))}
    out["rank_displacement"] = rk
    return out
