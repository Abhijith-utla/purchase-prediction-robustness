#!/usr/bin/env python3
"""Phase 13 error analysis. Two clearly separated sources:
 (A) HELD-OUT, from the frozen scorer's AGGREGATE output only (results/final_scores/final_results.json): exact confusion counts, slice tables, rank displacement, metric contrasts. Nothing is recomputed from test data.
 (B) DEVELOPMENT, POST-REVEAL, descriptive: from existing authorized development artifacts (selection out-of-fold predictions of the locked configurations; nested outer-fold corruption pilots, no-PageValues panel) and data/development. No model is fitted, no prediction is generated, no rule or threshold changes.
Never reads protected test features or labels. Writes results/phase13/, phases/13/, paper/figures/fig_threshold_vs_ranking.*"""
import csv, hashlib, json, os, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
import ospi_dev as D, ospi_stats as S, ospi_pipeline as PL
from scipy.stats import spearmanr
J = lambda p: json.load(open(os.path.join(ROOT, p)))
res = J("results/final_scores/final_results.json"); lock = J("phases/09/final_lock.json"); sec = res["secondary_metrics_at_frozen_threshold"]
def out(p): q = os.path.join(ROOT, p); os.makedirs(os.path.dirname(q), exist_ok=True); return q
def wtxt(p, lines):
    with open(out(p), "w") as f: f.write("\n".join(lines).rstrip("\n") + "\n")
def wcsv(p, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(out(p), "w", newline="") as f: w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
PN = ["NPV", "FULL"]; L = ["lr", "rf", "xgb"]; NAME = {"lr": "LR", "rf": "RF", "xgb": "XGB"}; G = {"NPV": ["counts", "durations", "analytics_bounce_exit"], "FULL": ["counts", "durations", "analytics_bounce_exit", "pagevalues"]}
SHORT = {"clean": "clean", "group:counts": "counts outage", "group:durations": "durations outage", "group:analytics_bounce_exit": "bounce/exit outage", "group:pagevalues": "PageValues outage"}
THR = {k: v["threshold"] for k, v in lock["thresholds"].items()}; n_test = res["n_test"]; pos_test = int(round(res["prevalence"] * n_test)); neg_test = n_test - pos_test
f4 = lambda v: "-" if v is None else f"{v:.4f}"; f3 = lambda v: "-" if v is None else f"{v:.3f}"
OUT = {"labels": {"A": "HELD-OUT aggregate (frozen scorer)", "B": "DEVELOPMENT, post-reveal, descriptive"}}
# ============ A1 exact confusion counts from aggregates (deterministic conditions only; random-masking values are draw means)
conf = []
for p in PN:
    for m in L:
        for c in ["clean"] + [f"group:{g}" for g in G[p]]:
            s = sec[f"{p}|{m}|{c}"]; tp = s["recall"]["hat"] * pos_test; tn = s["accuracy"]["hat"] * n_test - tp; fp = neg_test - tn; fn = pos_test - tp
            vals = [tp, fp, fn, tn]; assert all(abs(v - round(v)) < 1e-6 and v > -1e-6 for v in vals), (p, m, c, vals); tp, fp, fn, tn = (int(round(v)) for v in vals)
            assert abs((tp / (tp + fp) if tp + fp else 0.0) - s["precision"]["hat"]) < 1e-9, (p, m, c)
            conf.append(dict(panel=p, model=m, condition=c, n=n_test, positives=pos_test, TP=tp, FP=fp, FN=fn, TN=tn, predicted_positive=tp + fp, precision_undefined=(tp + fp == 0), recall=s["recall"]["hat"], precision=s["precision"]["hat"], f1=s["f1"]["hat"], balanced_accuracy=s["balanced_accuracy"]["hat"], accuracy=s["accuracy"]["hat"], roc_auc=s["roc_auc"]["hat"], ap=res["ap"][f"{p}|{m}|{c}"]["hat"], threshold=THR[f"{p}|{m}"]))
OUT["A1_confusion"] = conf; wcsv("phases/13/tables/heldout_confusion.csv", conf)
T = [f"# Held-out confusion counts at the frozen development thresholds (n = {n_test}, purchases = {pos_test}; reconstructed exactly from the scorer's recall and accuracy; deterministic conditions only)", "", "| Panel | Model | Condition | TP | FP | FN | TN | Predicted positive | Recall | Precision | F1 | Bal. acc. | Accuracy | ROC-AUC | AP |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in conf: T.append(f"| {r['panel']} | {NAME[r['model']]} | {SHORT[r['condition']]} | {r['TP']} | {r['FP']} | {r['FN']} | {r['TN']} | {r['predicted_positive']} | {f4(r['recall'])} | {f4(r['precision'])} | {f4(r['f1'])} | {f4(r['balanced_accuracy'])} | {f4(r['accuracy'])} | {f4(r['roc_auc'])} | {f4(r['ap'])} |")
T += ["", "The trivial rule \"predict no purchase\" has accuracy %.4f on this test set." % (neg_test / n_test)]; wtxt("phases/13/tables/heldout_confusion.md", T)
# ============ A2 held-out slices (exploratory)
slices = []
for k, v in res["error_analysis_slices"].items():
    p, m, name = k.split("|"); npos = int(round(v["n"] * v["prevalence"])); pr = v["prevalence"]; ap = v.get("ap")
    note = "excluded from conclusions (17 sessions, 1 purchase)" if name == "VisitorType=Other" else ("few purchases (<30)" if npos < 30 else "")
    if v["recall"] == 0 and v["precision"] == 0: note = (note + "; " if note else "") + "precision 0 or undefined: no flag stored"
    slices.append(dict(panel=p, model=m, slice=name, n=v["n"], purchases=npos, prevalence=pr, ap=ap, ap_lo=(v.get("ap_ci95") or [None, None])[0], ap_hi=(v.get("ap_ci95") or [None, None])[1], ap_minus_prevalence=None if ap is None else ap - pr, ap_over_prevalence=None if ap is None else ap / pr, ap_skill=None if ap is None else (ap - pr) / (1 - pr), recall=v["recall"], precision=v["precision"], note=note))
OUT["A2_slices"] = slices; wcsv("phases/13/tables/heldout_slices.csv", slices)
T = ["# Held-out error-analysis slices (EXPLORATORY; clean predictions; frozen thresholds). Compare AP across slices only with the slice prevalence in view.", "AP lift = AP / prevalence; skill = (AP - prevalence) / (1 - prevalence). Neither makes slices with different prevalence fully comparable. AP intervals: marginal 95% cluster bootstrap. Recall and precision intervals were not produced by the scorer.", "", "| Panel | Model | Slice | n | Purchases | Prevalence | AP [95%] | AP lift | Skill | Recall | Precision | Note |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in slices: T.append(f"| {r['panel']} | {NAME[r['model']]} | {r['slice']} | {r['n']} | {r['purchases']} | {f3(r['prevalence'])} | {f3(r['ap'])} [{f3(r['ap_lo'])}, {f3(r['ap_hi'])}] | {'-' if r['ap'] is None else '%.2f' % r['ap_over_prevalence']} | {f3(r['ap_skill'])} | {f3(r['recall'])} | {f3(r['precision'])} | {r['note']} |")
wtxt("phases/13/tables/heldout_slices.md", T)
# ============ A3 rank displacement; A4 metric contrasts
rank = [dict(panel=k.split("|")[0], model=k.split("|")[1], condition=k.split("|")[2], spearman=v["spearman_clean_vs_outage"], top_decile_retained=v["top10pct_retained"]) for k, v in res["rank_displacement"].items()]; OUT["A3_rank"] = rank
T = ["# Held-out rank displacement under group outages (descriptive; no intervals were produced)", "Top-decile retention = share of sessions with score >= the 90th-percentile score under clean input that are also >= the 90th-percentile score under the outage. This quantile definition keeps ties, so either set can contain more than 10% of sessions.", "", "| Panel | Model | Outage | Spearman | Top-decile retained |", "|---|---|---|---|---|"] + [f"| {r['panel']} | {NAME[r['model']]} | {SHORT[r['condition']]} | {f4(r['spearman'])} | {f4(r['top_decile_retained'])} |" for r in rank]
wtxt("phases/13/tables/heldout_rank_displacement.md", T)
byk = {(r["panel"], r["model"], r["condition"]): r for r in conf}; delta = []
for (p, m, c), r in byk.items():
    if c != "clean":
        b = byk[(p, m, "clean")]; delta.append(dict(panel=p, model=m, condition=c, **{f"d_{k}": r[k] - b[k] for k in ("ap", "roc_auc", "f1", "recall", "precision", "balanced_accuracy", "accuracy")}, d_predicted_positive=r["predicted_positive"] - b["predicted_positive"]))
OUT["A4_deltas"] = delta
T = ["# Held-out change from clean to each outage (outage minus clean; point estimates)", "", "| Panel | Model | Outage | dAP | dROC-AUC | dF1 | dRecall | dPrecision | dBal. acc. | dAccuracy | d predicted positive |", "|---|---|---|---|---|---|---|---|---|---|---|"] + [f"| {r['panel']} | {NAME[r['model']]} | {SHORT[r['condition']]} | " + " | ".join(f"{r['d_' + k]:+.4f}" for k in ("ap", "roc_auc", "f1", "recall", "precision", "balanced_accuracy", "accuracy")) + f" | {r['d_predicted_positive']:+d} |" for r in delta]
wtxt("phases/13/tables/heldout_metric_changes.md", T)
# ============ B development, post-reveal
X, y, fold, grp = D.data(); ids = X.index.values; yy = y.values; n_dev = len(yy); cut = lock["analysis"]["dev_productrelated_tercile_cutoffs"]
B_ = lock["analysis"]["B"]; W = S.group_bootstrap_weights(grp.values, B_, 1)
def pooled(files):
    z = [D.load_npz(os.path.join(ROOT, f)) for f in files]; r = np.concatenate([a["row_id"] for a in z]); s = np.concatenate([a["score"] for a in z]); o = np.argsort(r)
    if not np.array_equal(r[o], ids): raise RuntimeError("artifacts do not cover the development rows exactly once: " + files[0])
    return s[o]
def oof(p, m):
    c = lock["selected"][f"{p}|{m}"]["config"]; return pooled([f"results/dev/selection/SEL.{p}.{m}.base.c{c:02d}.f{f}.npz" for f in range(5)])
pr_ = X["ProductRelated"].values
sl = {"all": np.ones(n_dev, bool)}; sl.update({"VisitorType=" + v: (X["VisitorType"].values == v) for v in sorted(X["VisitorType"].unique())}); sl.update({"Weekend=" + v: (X["Weekend"].values == v) for v in sorted(X["Weekend"].unique())}); sl["SpecialDay>0"] = X["SpecialDay"].values > 0
sl.update({"ProductRelated_T1": pr_ <= cut[0], "ProductRelated_T2": (pr_ > cut[0]) & (pr_ <= cut[1]), "ProductRelated_T3": pr_ > cut[1]})
q = lambda b: [float(v) for v in np.nanquantile(b, [0.025, 0.975])]
devsl = []
for p in PN:
    ss = dict(sl)
    if p == "FULL": ss["PageValues==0"] = X["PageValues"].values == 0; ss["PageValues>0"] = X["PageValues"].values > 0
    for m in L:
        s = oof(p, m); t = THR[f"{p}|{m}"]
        for name, mk in ss.items():
            ns = int(mk.sum()); npos = int(yy[mk].sum()); hw = mk.astype(float)[None]; Wb = W * mk[None].astype(float); Wb = Wb[Wb.sum(1) > 0]
            tm = S.threshold_metrics_batch(yy, s, t, hw); bt = S.threshold_metrics_batch(yy, s, t, Wb); ap = float(S.weighted_ap_batch(yy, s, hw)[0]); apb = S.weighted_ap_batch(yy, s, Wb); pred = int(((s >= t) & mk).sum())
            rec_f = bt["recall"][np.isfinite(bt["recall"])]; und = float(bt["precision_undefined"].mean()); prec_b = bt["precision"][~bt["precision_undefined"]]
            devsl.append(dict(panel=p, model=m, slice=name, n=ns, purchases=npos, prevalence=npos / ns, ap=ap, ap_lo=q(apb)[0], ap_hi=q(apb)[1], ap_over_prevalence=ap / (npos / ns), ap_skill=(ap - npos / ns) / (1 - npos / ns), predicted_positive=pred,
                              recall=float(tm["recall"][0]), recall_lo=q(rec_f)[0], recall_hi=q(rec_f)[1], precision=float(tm["precision"][0]) if pred else None, precision_lo=q(prec_b)[0] if prec_b.size > 0.5 * B_ else None, precision_hi=q(prec_b)[1] if prec_b.size > 0.5 * B_ else None,
                              precision_undefined_point=(pred == 0), precision_undefined_replicate_fraction=und, valid_ap_replicates=int(np.isfinite(apb).sum()), few_purchases=npos < 30))
OUT["B1_dev_slices"] = devsl; wcsv("phases/13/tables/development_slices.csv", devsl)
ci = lambda v, lo, hi: "-" if v is None else f"{v:.3f} [{f3(lo)}, {f3(hi)}]"
T = [f"# DEVELOPMENT slices (post-reveal; descriptive; n = {n_dev}). Not held-out performance.", "Predictions: stage-1 selection out-of-fold predictions of the locked configurations. Thresholds are the frozen ones, which were CHOSEN on these same predictions, so threshold metrics are optimistic. Marginal 95%% duplicate-group cluster bootstrap intervals (B = %d, weights seed 1)." % B_, "", "| Panel | Model | Slice | n | Purchases | Prevalence | AP [95%] | AP lift | Recall [95%] | Precision [95%] | Predicted positive | Note |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in devsl: T.append(f"| {r['panel']} | {NAME[r['model']]} | {r['slice']} | {r['n']} | {r['purchases']} | {f3(r['prevalence'])} | {ci(r['ap'], r['ap_lo'], r['ap_hi'])} | {r['ap_over_prevalence']:.2f} | {ci(r['recall'], r['recall_lo'], r['recall_hi'])} | {ci(r['precision'], r['precision_lo'], r['precision_hi'])} | {r['predicted_positive']} | {'few purchases' if r['few_purchases'] else ''}{' ; precision undefined' if r['precision_undefined_point'] else ''} |")
wtxt("phases/13/tables/development_slices.md", T)
# ---- B2 outage transitions and score changes (NPV pilot, nested outer-fold models)
def pilot(m, cond): return pooled([f"results/dev/pilot/DPILOT.NPV.{m}.o{o}.{cond.replace(':', '_')}.npz" for o in range(5)])
trans = []; scores = {}
for m in L:
    c0 = pilot(m, "clean"); t = THR[f"NPV|{m}"]; scores[(m, "clean")] = c0
    for g in G["NPV"]:
        s = pilot(m, f"group:{g}"); scores[(m, g)] = s; a = c0 >= t; b = s >= t; pos = yy == 1; neg = ~pos; d = s - c0
        top0 = c0 >= np.quantile(c0, 0.9); top1 = s >= np.quantile(s, 0.9)
        r = dict(model=m, condition=f"group:{g}", n=n_dev, purchases=int(pos.sum()), threshold=t, TP_to_FN=int((pos & a & ~b).sum()), FN_to_TP=int((pos & ~a & b).sum()), TN_to_FP=int((neg & ~a & b).sum()), FP_to_TN=int((neg & a & ~b).sum()),
                 recall_clean=float((a & pos).sum() / pos.sum()), recall_outage=float((b & pos).sum() / pos.sum()), predicted_positive_clean=int(a.sum()), predicted_positive_outage=int(b.sum()), precision_clean=float((a & pos).sum() / a.sum()) if a.sum() else None, precision_outage=float((b & pos).sum() / b.sum()) if b.sum() else None,
                 accuracy_clean=float((a == pos).mean()), accuracy_outage=float((b == pos).mean()), roc_auc_clean=float(S.weighted_roc_auc_batch(yy, c0, np.ones((1, n_dev)))[0]), roc_auc_outage=float(S.weighted_roc_auc_batch(yy, s, np.ones((1, n_dev)))[0]), ap_clean=float(S.average_precision(yy, c0)), ap_outage=float(S.average_precision(yy, s)),
                 spearman=float(spearmanr(c0, s).correlation), top_decile_retained=float((top0 & top1).sum() / top0.sum()), top_set_size_clean=int(top0.sum()), top_set_size_outage=int(top1.sum()))
        for lab, mk in (("purchase", pos), ("non_purchase", neg)):
            r.update({f"dscore_{lab}_mean": float(d[mk].mean()), f"dscore_{lab}_median": float(np.median(d[mk])), f"dscore_{lab}_p10": float(np.quantile(d[mk], 0.1)), f"dscore_{lab}_p90": float(np.quantile(d[mk], 0.9)), f"dscore_{lab}_share_decreased": float((d[mk] < 0).mean()), f"score_{lab}_clean_median": float(np.median(c0[mk])), f"score_{lab}_outage_max": float(s[mk].max()), f"score_{lab}_outage_median": float(np.median(s[mk]))})
        trans.append(r)
OUT["B2_dev_transitions"] = trans; wcsv("phases/13/tables/development_transitions.csv", trans)
T = ["# DEVELOPMENT paired transitions under group outages, no-PageValues panel (post-reveal; descriptive)", "Nested outer-fold pilot models (configuration chosen inside each outer fold, so it can differ from the locked one) scored on the same development rows clean and under the outage, cut at the frozen thresholds (derived from stage-1 predictions: model and threshold are not perfectly matched).", "", "| Model | Outage | TP to FN | FN to TP | TN to FP | FP to TN | Recall clean to outage | Predicted positive | Accuracy | ROC-AUC | AP |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in trans: T.append(f"| {NAME[r['model']]} | {SHORT[r['condition']]} | {r['TP_to_FN']} | {r['FN_to_TP']} | {r['TN_to_FP']} | {r['FP_to_TN']} | {r['recall_clean']:.4f} to {r['recall_outage']:.4f} | {r['predicted_positive_clean']} to {r['predicted_positive_outage']} | {r['accuracy_clean']:.4f} to {r['accuracy_outage']:.4f} | {r['roc_auc_clean']:.4f} to {r['roc_auc_outage']:.4f} | {r['ap_clean']:.4f} to {r['ap_outage']:.4f} |")
T += ["", "## Score changes (outage score minus clean score) and rank displacement", "| Model | Outage | Purchases: mean / median / p10 / p90 / share decreased | Non-purchases: mean / median / p10 / p90 / share decreased | Max outage score (purchases) vs threshold | Spearman | Top-decile retained (set sizes) |", "|---|---|---|---|---|---|---|"]
for r in trans: T.append(f"| {NAME[r['model']]} | {SHORT[r['condition']]} | " + " | ".join(" / ".join(f"{r[f'dscore_{lab}_{k}']:+.4f}" for k in ("mean", "median", "p10", "p90")) + f" / {r[f'dscore_{lab}_share_decreased']:.3f}" for lab in ("purchase", "non_purchase")) + f" | {r['score_purchase_outage_max']:.4f} vs {r['threshold']:.4f} | {r['spearman']:.4f} | {r['top_decile_retained']:.4f} ({r['top_set_size_clean']}, {r['top_set_size_outage']}) |")
wtxt("phases/13/tables/development_transitions.md", T)
fill = {}
for c in ("BounceRates", "ExitRates", "PageValues"):
    v = X[c].values.astype(float); fill[c] = dict(mean=float(v.mean()), median=float(np.median(v)), share_zero=float((v == 0).mean()), share_below_mean=float((v < v.mean()).mean()), mean_purchases=float(v[yy == 1].mean()), mean_non_purchases=float(v[yy == 0].mean()), share_zero_purchases=float((v[yy == 1] == 0).mean()), q90=float(np.quantile(v, 0.9)))
OUT["B3_dev_fill_context"] = fill
T = ["# DEVELOPMENT context for the mean-fill behaviour (post-reveal; descriptive facts about the features, not a test of any mechanism)", "An outage replaces the column by the training mean. These are the development distributions of the affected columns.", "", "| Column | Mean (about the fill value) | Median | Share zero | Share below the mean | 90th percentile | Mean, purchases | Mean, non-purchases | Share zero, purchases |", "|---|---|---|---|---|---|---|---|---|"] + [f"| {c} | {v['mean']:.5f} | {v['median']:.5f} | {v['share_zero']:.3f} | {v['share_below_mean']:.3f} | {v['q90']:.5f} | {v['mean_purchases']:.5f} | {v['mean_non_purchases']:.5f} | {v['share_zero_purchases']:.3f} |" for c, v in fill.items()]
wtxt("phases/13/tables/development_fill_context.md", T)
# ---- B4 illustrative cases: deterministic selection rule (smallest SHA-256 of the row id), defined after the reveal
h = lambda r: hashlib.sha256(str(int(r)).encode()).hexdigest()
m = "xgb"; t = THR["NPV|xgb"]; c0 = scores[(m, "clean")]; s = scores[(m, "analytics_bounce_exit")]; sel_oof = oof("NPV", "xgb")
sets = {"TP to FN under bounce/exit outage (pilot models)": ((yy == 1) & (c0 >= t) & (s < t), c0, s), "false negative, clean (selection out-of-fold)": ((yy == 1) & (sel_oof < t), sel_oof, None), "false positive, clean (selection out-of-fold)": ((yy == 0) & (sel_oof >= t), sel_oof, None)}
cases = []
for label, (mk, a, b) in sets.items():
    picks = sorted(ids[mk], key=h)[:3]
    for r in picks:
        i = int(np.searchsorted(ids, r)); row = {"case_type": label, "row_id": int(r), "pool_size": int(mk.sum()), "purchase": int(yy[i]), "score_clean": float(a[i]), "score_outage": None if b is None else float(b[i]), "threshold": t}
        row.update({c: (X.loc[r, c] if isinstance(X.loc[r, c], str) else float(X.loc[r, c])) for c in ["Administrative", "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues", "SpecialDay", "Month", "VisitorType", "Weekend"]}); cases.append(row)
OUT["B4_cases"] = cases; wcsv("phases/13/tables/development_cases.csv", cases)
T = ["# DEVELOPMENT illustrative cases, XGBoost, no-PageValues panel (post-reveal)", "Selection rule (deterministic, set after the reveal, independent of feature values): within each pool, the three rows with the smallest SHA-256 of the row id. Illustrations only: they are not representative samples and support no general claim. PageValues is shown for context and is NOT an input of this model.", "", "| Case type (pool size) | Row | Purchase | Score clean to outage | Threshold | Admin pages | Product pages | Product duration (s) | BounceRates | ExitRates | PageValues (not used) | SpecialDay | Month | Visitor | Weekend |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in cases: T.append(f"| {r['case_type']} ({r['pool_size']}) | {r['row_id']} | {r['purchase']} | {r['score_clean']:.3f}" + ("" if r["score_outage"] is None else f" to {r['score_outage']:.3f}") + f" | {r['threshold']:.3f} | {r['Administrative']:.0f} | {r['ProductRelated']:.0f} | {r['ProductRelated_Duration']:.0f} | {r['BounceRates']:.4f} | {r['ExitRates']:.4f} | {r['PageValues']:.2f} | {r['SpecialDay']:.1f} | {r['Month']} | {r['VisitorType']} | {r['Weekend']} |")
wtxt("phases/13/tables/development_cases.md", T)
# ============ figure: ranking vs fixed-threshold behaviour (held-out, no-PageValues panel)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
STY = {"lr": ("#0072B2", "o"), "rf": ("#D55E00", "s"), "xgb": ("#009E73", "^")}; conds = ["clean"] + [f"group:{g}" for g in G["NPV"]]; lab = ["clean", "counts", "durations", "bounce/\nexit"]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.7)); fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.19, wspace=0.32); vals = []
for ax, (key, title, ylim) in zip(axs, (("ap", "(a) Average precision", (0.0, 0.5)), ("roc_auc", "(b) ROC-AUC", (0.5, 0.85)), ("recall", "(c) Recall at frozen threshold", (0.0, 0.9)))):
    for m, off in zip(L, (-0.18, 0, 0.18)):
        for j, c in enumerate(conds):
            d = res["ap"][f"NPV|{m}|{c}"] if key == "ap" else sec[f"NPV|{m}|{c}"][key]; v, (lo, hi) = d["hat"], d["ci95"]
            ax.errorbar([j + off], [v], yerr=[[v - lo], [hi - v]], color=STY[m][0], marker=STY[m][1], ms=4, capsize=2, lw=0.9, ls="none", label=NAME[m] if j == 0 else None); vals.append(dict(metric=key, model=m, condition=c, value=v, lo=lo, hi=hi))
    ax.set_title(title, loc="left"); ax.set_xticks(range(4)); ax.set_xticklabels(lab); ax.set_ylim(*ylim)
    if key == "ap": ax.axhline(res["prevalence"], ls=":", c="0.45", lw=1); ax.text(3.45, res["prevalence"] + 0.01, "prevalence", ha="right", fontsize=6.5, color="0.35")
    if key == "recall": ax.annotate(f"XGB {sec['NPV|xgb|group:analytics_bounce_exit']['recall']['hat']:.3f}", xy=(3.18, sec["NPV|xgb|group:analytics_bounce_exit"]["recall"]["hat"]), xytext=(1.75, 0.07), fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6, color="0.4"), color=STY["xgb"][0])
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=7.5)
fig.text(0.5, 0.012, "Held-out, panel without PageValues, group outages (columns mean-filled). Bars: marginal 95% intervals; y ranges differ and (b) does not start at 0.", ha="center", fontsize=6.3, color="0.3")
for ext in ("pdf", "png"): fig.savefig(out(f"paper/figures/fig_threshold_vs_ranking.{ext}"), dpi=300, metadata={"CreationDate": None} if ext == "pdf" else None)
plt.close(fig); wcsv("paper/figures/fig_threshold_vs_ranking_values.csv", vals)
# ============ observations register (every number formatted from artifacts)
ci2 = lambda d: f"{d['hat']:.4f} [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]"; cf = lambda p, m, c: byk[(p, m, c)]; tr = {(r["model"], r["condition"]): r for r in trans}; dsl = {(r["panel"], r["model"], r["slice"]): r for r in devsl}; hs = {(r["panel"], r["model"], r["slice"]): r for r in slices}
OB = []
def obs(i, title, source, n, prevalence, values, uncertainty, limits, role): OB.append(dict(id=i, observation=title, data_role=role, evidence=source, sample=n, prevalence=prevalence, values=values, uncertainty=uncertainty, limitations=limits))
a, b = cf("NPV", "xgb", "clean"), cf("NPV", "xgb", "group:analytics_bounce_exit"); sa, sb = sec["NPV|xgb|clean"], sec["NPV|xgb|group:analytics_bounce_exit"]
obs("O13-01", "Without PageValues, the bounce/exit outage almost removes XGBoost's purchase detections at the frozen threshold while ordinary accuracy rises", "final_results.json secondary_metrics_at_frozen_threshold; tables/heldout_confusion.md", f"{n_test} sessions, {pos_test} purchases", f"{res['prevalence']:.4f}",
    f"recall {ci2(sa['recall'])} to {ci2(sb['recall'])}; accuracy {ci2(sa['accuracy'])} to {ci2(sb['accuracy'])}; TP {a['TP']} to {b['TP']}; predicted positive {a['predicted_positive']} to {b['predicted_positive']}; predicting no purchase at all scores {neg_test / n_test:.4f}", "marginal session-bootstrap 95% intervals per condition (not a paired interval for the change)", "one threshold chosen on development data; mean fill; synthetic outage; accuracy is dominated by the majority class", "held-out, registered secondary metrics")
r = tr[("xgb", "group:analytics_bounce_exit")]
obs("O13-02", "The same pattern appears on development data, where it can be followed session by session", "tables/development_transitions.md, development_fill_context.md", f"{r['n']} development sessions, {r['purchases']} purchases", f"{r['purchases'] / r['n']:.4f}",
    f"recall {r['recall_clean']:.4f} to {r['recall_outage']:.4f}; TP to FN {r['TP_to_FN']}, FN to TP {r['FN_to_TP']}; purchase scores decreased in {r['dscore_purchase_share_decreased']:.3f} of cases (median change {r['dscore_purchase_median']:+.4f}); mean-fill values: BounceRates {fill['BounceRates']['mean']:.4f} ({fill['BounceRates']['share_below_mean']:.3f} of sessions lie below it), ExitRates {fill['ExitRates']['mean']:.4f} ({fill['ExitRates']['share_below_mean']:.3f} below)", "point counts only", "post-reveal development analysis; nested outer-fold models, threshold from stage-1 predictions; that mean filling causes the drop is a hypothesis not tested by a controlled comparison", "development, post-reveal, descriptive")
parts = "; ".join(f"{NAME[m]} AP {cf('NPV', m, 'group:analytics_bounce_exit')['ap'] - cf('NPV', m, 'clean')['ap']:+.4f}, ROC-AUC {cf('NPV', m, 'group:analytics_bounce_exit')['roc_auc'] - cf('NPV', m, 'clean')['roc_auc']:+.4f}, recall {cf('NPV', m, 'group:analytics_bounce_exit')['recall'] - cf('NPV', m, 'clean')['recall']:+.4f}" for m in L)
parts2 = "; ".join(f"{NAME[m]} recall {cf('NPV', m, 'group:durations')['recall'] - cf('NPV', m, 'clean')['recall']:+.4f}, accuracy {cf('NPV', m, 'group:durations')['accuracy'] - cf('NPV', m, 'clean')['accuracy']:+.4f}, AP {cf('NPV', m, 'group:durations')['ap'] - cf('NPV', m, 'clean')['ap']:+.4f}" for m in L)
obs("O13-03", "Ranking quality and fixed-threshold performance can move by very different amounts and in different directions", "tables/heldout_metric_changes.md; paper/figures/fig_threshold_vs_ranking", f"{n_test} sessions, {pos_test} purchases", f"{res['prevalence']:.4f}", f"bounce/exit outage, change from clean: {parts}. Durations outage: {parts2}", "point changes; per-condition marginal intervals in the figure; no paired intervals for threshold metrics", "metrics are on different scales; thresholds were not re-tuned by design", "held-out, registered secondary metrics")
z = "; ".join(f"{NAME[m]} recall {hs[('FULL', m, 'PageValues==0')]['recall']:.4f} ({int(round(hs[('FULL', m, 'PageValues==0')]['recall'] * hs[('FULL', m, 'PageValues==0')]['purchases']))} of {hs[('FULL', m, 'PageValues==0')]['purchases']} purchases), AP {hs[('FULL', m, 'PageValues==0')]['ap']:.4f} [{hs[('FULL', m, 'PageValues==0')]['ap_lo']:.4f}, {hs[('FULL', m, 'PageValues==0')]['ap_hi']:.4f}], lift {hs[('FULL', m, 'PageValues==0')]['ap_over_prevalence']:.2f}" for m in L)
zd = "; ".join(f"{NAME[m]} recall {dsl[('FULL', m, 'PageValues==0')]['recall']:.4f} [{dsl[('FULL', m, 'PageValues==0')]['recall_lo']:.4f}, {dsl[('FULL', m, 'PageValues==0')]['recall_hi']:.4f}]" for m in L)
q0 = hs[("FULL", "lr", "PageValues==0")]; qd = dsl[("FULL", "lr", "PageValues==0")]
obs("O13-04", "With PageValues, the frozen thresholds detect almost no purchases among sessions whose PageValues is zero, although AP within these sessions stays above their prevalence", "final_results.json error_analysis_slices; tables/heldout_slices.md; tables/development_slices.md", f"held-out {q0['n']} sessions, {q0['purchases']} purchases; development {qd['n']} sessions, {qd['purchases']} purchases", f"held-out {q0['prevalence']:.4f}; development {qd['prevalence']:.4f}", f"held-out: {z}. development: {zd}", "held-out AP marginal intervals only (recall and precision intervals not produced); development intervals marginal", "exploratory slice defined on a feature that is itself highly predictive; slice AP must be read against its own prevalence; no significance claim; the development thresholds were chosen on these same development predictions; an interval printed as [0.0000, 0.0000] is degenerate (no purchase detected in any replicate) and is not evidence of certainty", "held-out exploratory + development post-reveal")
rk = {(r_["model"]): r_ for r_ in rank if r_["panel"] == "FULL" and r_["condition"] == "group:pagevalues"}
v = "; ".join(f"{NAME[m]} Spearman {rk[m]['spearman']:.4f}, top-decile retained {rk[m]['top_decile_retained']:.4f}, false positives {cf('FULL', m, 'clean')['FP']} to {cf('FULL', m, 'group:pagevalues')['FP']}, AP {cf('FULL', m, 'clean')['ap']:.4f} to {cf('FULL', m, 'group:pagevalues')['ap']:.4f}" for m in L)
obs("O13-05", "Removing PageValues at test time reorders sessions substantially (rank correlation falls furthest for the random forest; top-decile retention is 0.25 to 0.28 for all three)", "final_results.json rank_displacement; tables/heldout_rank_displacement.md; heldout_confusion.md", f"{n_test} sessions, {pos_test} purchases", f"{res['prevalence']:.4f}", v, "no intervals for rank measures", "the final pipelines fill the removed column with the development mean %.2f although the median is 0; that this inflates scores is a hypothesis; no development counterpart (full-panel pilot not run); top-decile sets are quantile-defined and may include ties" % fill["PageValues"]["mean"], "held-out, descriptive")
S12 = res["S1_S2"]; e = lambda tr_, p, m, c: f"{S12[f'{tr_}|{p}|{m}|{c}']['diff_to_primary']:+.4f} [{S12[f'{tr_}|{p}|{m}|{c}']['diff_ci95'][0]:+.4f}, {S12[f'{tr_}|{p}|{m}|{c}']['diff_ci95'][1]:+.4f}]"
v = "20% random masking, AP minus primary: " + "; ".join(f"{p} native NaN RF {e('s1', p, 'rf', 'rand:0.20')}, XGB {e('s1', p, 'xgb', 'rand:0.20')}; median fill LR {e('s2', p, 'lr', 'rand:0.20')}, RF {e('s2', p, 'rf', 'rand:0.20')}, XGB {e('s2', p, 'xgb', 'rand:0.20')}" for p in PN)
obs("O13-06", "How missing values are represented changes robustness, and differently for each model", "final_results.json S1_S2; phases/12/tables/sensitivity_ap.csv", f"{n_test} sessions, {pos_test} purchases", f"{res['prevalence']:.4f}", v, "marginal 95% intervals of the paired difference to the primary pipeline; no correction for the number of comparisons", "appendix analysis; hyperparameters not retuned for S1/S2; native NaN was fitted on complete data; no between-model intervals; no tested mechanism", "held-out, appendix descriptive")
h = res["H1"]; hwA = [(h["A_clean"]["hi"][i] - h["A_clean"]["lo"][i]) / 2 for i in range(3)]; hwB = [(h["B_corrupted"]["hi"][i][k] - h["B_corrupted"]["lo"][i][k]) / 2 for i in range(3) for k in range(4)]; hats = [abs(h["B_corrupted"]["hat"][i][k]) for i in range(3) for k in range(4)]
elig = [v_ for k_, v_ in h["cells"].items() if not v_.startswith("no_claim")]
obs("O13-07", "The primary comparisons without PageValues have limited statistical resolution", "final_results.json H1; phases/12/tables/h1_contrasts.md", f"{n_test} sessions, {pos_test} purchases, {res['n_groups']} bootstrap groups", f"{res['prevalence']:.4f}",
    f"simultaneous half-widths: clean {min(hwA):.4f} to {max(hwA):.4f}, corrupted {min(hwB):.4f} to {max(hwB):.4f}, against a margin of 0.02; corrupted point differences {min(hats):.4f} to {max(hats):.4f}; {sum(v_ == 'ordering_unresolved_at_c' for v_ in elig)} of {len(elig)} eligible cells unresolved", "simultaneous max-t intervals (confirmatory)", "unresolved is neither equivalence nor reversal; precision reflects one split and one training seed", "held-out, confirmatory")
OUT["observations"] = OB; wcsv("phases/13/observations.csv", OB)
wtxt("phases/13/observations.md", ["# Phase 13 observations (generated by tools/phase13_error_analysis.py)", ""] + [f"## {o['id']}. {o['observation']}\n- Data role: {o['data_role']}\n- Evidence: {o['evidence']}\n- Sample: {o['sample']}; prevalence {o['prevalence']}\n- Values: {o['values']}\n- Uncertainty: {o['uncertainty']}\n- Limitations: {o['limitations']}\n" for o in OB])
json.dump(OUT, open(out("results/phase13/error_analysis.json"), "w"), indent=1, sort_keys=True, default=float)
print("phase13 outputs written:", len(conf), "confusion rows,", len(slices), "held-out slices,", len(devsl), "development slices,", len(trans), "transition rows,", len(cases), "cases")
