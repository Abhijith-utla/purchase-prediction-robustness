"""Phase 08 development-only task implementations (manifest-driven). Reads ONLY data/development/dev.csv and the label-free split manifest (or a synthetic stand-in via OSPI_DEV_DIR for tests). Never touches data/protected or the vault.
Artifacts are deterministic (fixed zip timestamps, sorted JSON) so an identical recomputation reproduces the same SHA-256."""
import hashlib, io, json, os, pickle, warnings, zipfile
import numpy as np, pandas as pd
import ospi_pipeline as PL, ospi_corruption as K, ospi_stats as S
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def dev_dir(): return os.environ.get("OSPI_DEV_DIR") or ROOT
def out_root(): return os.environ.get("OSPI_OUT_ROOT") or ROOT
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p):
    with open(p, "rb") as f: return sha_bytes(f.read())
# ---------------- deterministic artifacts
def save_npz(path, **arrs):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for k in sorted(arrs):
            b = io.BytesIO(); np.save(b, np.asarray(arrs[k]), allow_pickle=False); zi = zipfile.ZipInfo(k + ".npy", date_time=(1980, 1, 1, 0, 0, 0)); zi.compress_type = zipfile.ZIP_STORED; z.writestr(zi, b.getvalue())
    os.replace(tmp, path)
def load_npz(path):
    with np.load(path, allow_pickle=False) as z: return {k: z[k] for k in z.files}
def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f, sort_keys=True, indent=1)
    os.replace(tmp, path)
def load_json(path):
    with open(path) as f: return json.load(f)
# ---------------- data
_D = {}
def data():
    """(X indexed by row_id, y, fold, group) for development rows only; integrity checked."""
    if "d" in _D: return _D["d"]
    base = dev_dir(); real = os.environ.get("OSPI_DEV_DIR") is None
    dp = os.path.join(base, "data/development/dev.csv") if real else os.path.join(base, "dev.csv"); mp = os.path.join(base, "data/splits/split_manifest.csv") if real else os.path.join(base, "split_manifest.csv")
    if real:
        meta = load_json(os.path.join(ROOT, "data/splits/split_meta.json"))
        if sha_file(dp) != meta["dev_csv_sha256"] or sha_file(mp) != meta["manifest_sha256"]: raise RuntimeError("development data or split manifest hash differs from split_meta.json")
    dev = pd.read_csv(dp, dtype={"Weekend": str, "Revenue": str}); man = pd.read_csv(mp)
    man = man[man.partition == "dev"].set_index("row_id")
    if dev.row_id.duplicated().any() or set(dev.row_id) != set(man.index): raise RuntimeError("dev row ids differ from the dev partition of the manifest")
    rv = set(dev.Revenue.unique())
    if not rv <= {"TRUE", "FALSE"}: raise RuntimeError(f"unexpected label values {rv}")
    dev = dev.sort_values("row_id").reset_index(drop=True); ids = dev.row_id.values
    X = dev[PL.PANELS["FULL"]].copy(); X.index = pd.Index(ids, name="row_id"); y = pd.Series((dev.Revenue == "TRUE").astype(int).values, index=X.index)
    fold = man.loc[ids, "dev_fold"].astype(int); fold.index = X.index; grp = man.loc[ids, "group_id"].astype(int); grp.index = X.index
    if set(fold.unique()) != set(range(5)): raise RuntimeError("expected 5 dev folds")
    if (grp.groupby(grp.values).apply(lambda g: fold[g.index].nunique()) != 1).any(): raise RuntimeError("a duplicate group spans several folds")
    _D["d"] = (X, y, fold, grp); return _D["d"]
def fold_ids(fold, which): return fold.index.values[np.isin(fold.values, list(which))]
def train_ids_for(row, fold):
    k = row["kind"]; f = row["fold"]; i = row["inner_fold"]
    if row["exp_id"].startswith("SEL."): return fold_ids(fold, [x for x in range(5) if x != int(f)])
    if row["exp_id"].startswith("NIN."): return fold_ids(fold, [x for x in range(5) if x not in (int(f), int(i))])
    if row["exp_id"].startswith("NOUT.") or row["exp_id"].startswith("SEED."): return fold_ids(fold, [x for x in range(5) if x != int(f)])
    if row["exp_id"].startswith("FITF."): return fold.index.values
    return None
def eval_ids_for(row, fold):
    if row["exp_id"].startswith("SEL.") or row["exp_id"].startswith("NOUT.") or row["exp_id"].startswith("SEED.") or row["exp_id"].startswith("DPILOT."): return fold_ids(fold, [int(row["fold"])])
    if row["exp_id"].startswith("NIN."): return fold_ids(fold, [int(row["inner_fold"])])
    return None
# ---------------- model helpers
def params_of(model, c): return PL.search_space(model)[int(c)] if model != "dummy" else {}
TREAT = {"base": "impute_train_mean_mode", "s1": "native_nan", "s2": "median_mode"}
def fit(model, panel, params, treatment, X, y, ids, seed=None):
    treatment = TREAT.get(treatment, treatment)
    pipe = PL.make_pipeline(model, panel, params, treatment)
    if seed is not None and model in ("rf", "xgb"): pipe.set_params(clf__random_state=int(seed))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); pipe.fit(X.loc[ids, PL.PANELS[panel]], y.loc[ids].values)
    return pipe, [f"{x.category.__name__}: {str(x.message)}" for x in w]
def predict(pipe, panel, X, ids):
    s = pipe.predict_proba(X.loc[ids, PL.PANELS[panel]])[:, 1]
    if not np.isfinite(s).all() or s.min() < 0 or s.max() > 1: raise RuntimeError("non-finite or out-of-range predictions")
    return s.astype(np.float64)
def choose(model, params_list, mean_aps):
    """Exact-tie rule on the unrounded float64 mean AP: max mean; exact ties -> lower complexity -> earlier configuration."""
    best = max(mean_aps.values()); t = sorted(c for c, v in mean_aps.items() if v == best)
    if len(t) > 1:
        cx = {c: PL.complexity(model, params_list[c]) for c in t}; m = min(cx.values()); t = [c for c in t if cx[c] == m]
    return int(t[0])
def pkl(obj): return np.frombuffer(pickle.dumps(obj, protocol=4), dtype=np.uint8)
def unpkl(a): return pickle.loads(np.asarray(a, dtype=np.uint8).tobytes())
def art(row): return os.path.join(out_root(), row["artifact"])
def art_id(man, i): return os.path.join(out_root(), man[i]["artifact"])
def fold_ap(y, ids, s): return float(S.average_precision(y.loc[ids].values, s))
# ---------------- tasks
def run(task, path):
    """Dispatch on the manifest row; writes the artifact at `path`."""
    row = task["row"]; man = task["manifest"]; i = row["exp_id"]; X, y, fold, grp = data(); pre = i.split(".")[0]
    if pre in ("SEL", "NIN"):
        tr = train_ids_for(row, fold); ev = eval_ids_for(row, fold); assert not set(tr) & set(ev)
        pipe, w = fit(row["model"], row["panel"], params_of(row["model"], row["config_idx"] or 0), row["treatment"], X, y, tr); s = predict(pipe, row["panel"], X, ev)
        save_npz(path, row_id=ev.astype(np.int64), score=s, n_train=np.array(len(tr)), warnings_json=np.array(json.dumps(w)))
    elif pre == "SELCFG": selcfg(task, path)
    elif pre == "THR": thr(task, path)
    elif pre == "NOUT": nout(task, path)
    elif pre == "ORIENT": orient(task, path)
    elif pre == "FITF": fitf(task, path)
    elif pre == "DPILOT": dpilot(task, path)
    elif pre == "PREC": prec(task, path)
    elif pre == "SEED":
        sel = load_json(art_id(man, "SELCFG.%s.%s" % (row["panel"], row["model"]))); tr = train_ids_for(row, fold); ev = eval_ids_for(row, fold)
        pipe, w = fit(row["model"], row["panel"], sel["selected_params"], "base", X, y, tr, seed=row["seed"]); save_npz(path, row_id=ev.astype(np.int64), score=predict(pipe, row["panel"], X, ev), warnings_json=np.array(json.dumps(w)))
    else: raise ValueError("unknown task " + i)
def _oof(man, pn, m, c, folds=range(5), prefix="SEL"):
    out = {}
    for f in folds:
        p = art_id(man, f"SEL.{pn}.{m}.base.c{int(c):02d}.f{f}")
        if os.path.exists(p): out[f] = load_npz(p)
    return out
def selcfg(task, path):
    row = task["row"]; man = task["manifest"]; pn, m = row["panel"], row["model"]; X, y, fold, grp = data(); n_cfg = 1 if m == "dummy" else int(task["n_configs"]); aps = {}; excluded = []; per_fold = {}; hashes = {}
    for c in range(n_cfg):
        o = _oof(man, pn, m, c)
        if len(o) != 5: excluded.append(c); continue                       # failed/missing fits: excluded from selection, never imputed
        per_fold[c] = [fold_ap(y, o[f]["row_id"], o[f]["score"]) for f in range(5)]; aps[c] = float(np.mean(np.array(per_fold[c], dtype=np.float64)))
        hashes[c] = sha_bytes(b"".join(sha_file(art_id(man, f"SEL.{pn}.{m}.base.c{c:02d}.f{f}")).encode() for f in range(5)))
    if not aps: raise RuntimeError(f"all configurations failed for {pn}/{m}")
    plist = [params_of(m, c) for c in range(n_cfg)]; sel = choose(m, plist, aps); o = _oof(man, pn, m, sel); ids = np.concatenate([o[f]["row_id"] for f in range(5)]); sc = np.concatenate([o[f]["score"] for f in range(5)])
    save_json(path, {"panel": pn, "model": m, "mean_fold_ap_by_config": {str(c): v for c, v in aps.items()}, "per_fold_ap_by_config": {str(c): v for c, v in per_fold.items()}, "excluded_configs": excluded, "selected_config": sel, "selected_params": plist[sel],
                     "selected_mean_fold_ap": aps[sel], "selected_pooled_oof_ap": float(S.average_precision(y.loc[ids].values, sc)), "oof_hash_by_config": {str(c): h for c, h in hashes.items()}, "label": "DEVELOPMENT selection-CV (selection-biased)"})
def thr(task, path):
    row = task["row"]; man = task["manifest"]; pn, m = row["panel"], row["model"]; X, y, fold, grp = data(); sel = load_json(art_id(man, f"SELCFG.{pn}.{m}")); o = _oof(man, pn, m, sel["selected_config"])
    ids = np.concatenate([o[f]["row_id"] for f in range(5)]); sc = np.concatenate([o[f]["score"] for f in range(5)]); yy = y.loc[ids].values
    t = S.dummy_threshold(sc) if m == "dummy" else S.select_threshold_f1(yy, sc); W = np.ones((1, len(yy))); tm = S.threshold_metrics_batch(yy, sc, t, W)
    save_json(path, {"panel": pn, "model": m, "threshold": t, "rule": "predefined 0.0 (always positive)" if m == "dummy" else "F1-max on pooled stage-1 OOF predictions of the selected config", "n": int(len(yy)), "prevalence": float(yy.mean()), "oof_f1": float(tm["f1"][0]), "oof_precision": float(tm["precision"][0]), "oof_recall": float(tm["recall"][0]),
                     "source": "development out-of-fold predictions only", "label": "DEVELOPMENT"})
def nout(task, path):
    row = task["row"]; man = task["manifest"]; pn, m, o = row["panel"], row["model"], int(row["fold"]); X, y, fold, grp = data(); n_cfg = 1 if m == "dummy" else int(task["n_configs"]); inner = [f for f in range(5) if f != o]; aps = {}; excl = []
    for c in range(n_cfg if m != "dummy" else 0):
        ps = [art_id(man, f"NIN.{pn}.{m}.o{o}.i{i}.c{c:02d}") for i in inner]
        if not all(os.path.exists(p) for p in ps): excl.append(c); continue
        v = []
        for i, p in zip(inner, ps): z = load_npz(p); v.append(fold_ap(y, z["row_id"], z["score"]))
        aps[c] = float(np.mean(np.array(v, dtype=np.float64)))
    if m != "dummy" and not aps: raise RuntimeError(f"all inner configurations failed for {pn}/{m}/o{o}")
    plist = [params_of(m, c) for c in range(n_cfg)]; c = 0 if m == "dummy" else choose(m, plist, aps); prm = {} if m == "dummy" else plist[c]; tr = train_ids_for(row, fold); ev = eval_ids_for(row, fold); assert not set(tr) & set(ev)
    pipe, w = fit(m, pn, prm, "base", X, y, tr); s = predict(pipe, pn, X, ev)
    save_npz(path, row_id=ev.astype(np.int64), score=s, selected_config=np.array(c), inner_mean_ap=np.array([aps.get(k, np.nan) for k in range(len(plist))]), model_pkl=pkl(pipe), warnings_json=np.array(json.dumps(w)), outer_ap=np.array(fold_ap(y, ev, s)))
def pooled(man, pn, m, prefix="NOUT"):
    z = [load_npz(art_id(man, f"{prefix}.{pn}.{m}.o{o}")) for o in range(5)]; return np.concatenate([a["row_id"] for a in z]), np.concatenate([a["score"] for a in z]), [float(a["outer_ap"]) for a in z]
PAIRS = [("lr", "rf"), ("lr", "xgb"), ("rf", "xgb")]
def orient(task, path):
    man = task["manifest"]; X, y, fold, grp = data(); res = {}; pooled_ap = {}
    for m in ("lr", "rf", "xgb"):
        ids, sc, per = pooled(man, "NPV", m); pooled_ap[m] = float(S.average_precision(y.loc[ids].values, sc)); res[m] = {"nested_pooled_outer_ap": pooled_ap[m], "nested_mean_outer_fold_ap": float(np.mean(per)), "outer_fold_ap": per}
    ori = {}
    for a, b in PAIRS: hi = a if pooled_ap[a] >= pooled_ap[b] else b; ori[f"{a}|{b}"] = {"a": hi, "b": b if hi == a else a, "difference_ap": abs(pooled_ap[a] - pooled_ap[b]), "tie": pooled_ap[a] == pooled_ap[b]}
    save_json(path, {"panel": "NPV", "basis": "nested pooled outer-fold clean AP; a = higher", "models": res, "orientation": ori, "label": "DEVELOPMENT"})
def fitf(task, path):
    row = task["row"]; man = task["manifest"]; pn, m, tr_ = row["panel"], row["model"], row["treatment"]; X, y, fold, grp = data(); sel = load_json(art_id(man, f"SELCFG.{pn}.{m}")); ids = fold.index.values
    pipe, w = fit(m, pn, sel["selected_params"], tr_, X, y, ids)
    import joblib; tmp = path + ".tmp"; os.makedirs(os.path.dirname(path), exist_ok=True); joblib.dump({"pipeline": pipe, "params": sel["selected_params"], "panel": pn, "model": m, "treatment": tr_, "train_rowid_sha256": sha_bytes(np.sort(ids).astype(np.int64).tobytes()), "warnings": w}, tmp); os.replace(tmp, path)
def mask_for(cond, panel, ids):
    if cond == "clean": return None
    kind, a, *b = cond.split(":")
    if kind == "rand": return K.random_cell_mask(ids, panel, float(a), int(b[0][1:]))
    if kind == "group": return K.group_outage_mask(ids, panel, a)
    raise ValueError(cond)
def dpilot(task, path):
    row = task["row"]; man = task["manifest"]; pn, m, o = row["panel"], row["model"], int(row["fold"]); X, y, fold, grp = data(); z = load_npz(art_id(man, f"NOUT.{pn}.{m}.o{o}")); pipe = unpkl(z["model_pkl"]); ev = eval_ids_for(row, fold)
    if not np.array_equal(ev, z["row_id"]): raise RuntimeError("row alignment differs from the outer-fold artifact")
    Xe = X.loc[ev, PL.PANELS[pn]]; mk = mask_for(row["condition_id"], pn, ev); info = {"condition": row["condition_id"]}
    if mk is not None: Xe = K.apply_mask(Xe, mk); info = K.realized_summary(mk); info["condition"] = row["condition_id"]
    s = pipe.predict_proba(Xe)[:, 1]
    if not np.isfinite(s).all(): raise RuntimeError("non-finite predictions under corruption")
    save_npz(path, row_id=ev.astype(np.int64), score=s.astype(np.float64), mask_json=np.array(json.dumps(info, sort_keys=True, default=str)))
def prec(task, path):
    """Development-only precision analysis on pooled outer-fold predictions (NPV, learned models, primary conditions). Orientation is recomputed from the clean pilot predictions (equal to the nested outer predictions)."""
    man = task["manifest"]; X, y, fold, grp = data(); B = int(task.get("B", 5000)); cfg = load_json(os.path.join(ROOT, "configs/phase06_statistics.json")); streams = cfg["resampling"]["streams"]
    def pool(m, cond):
        z = [load_npz(art_id(man, f"DPILOT.NPV.{m}.o{o}.{cond.replace(':', '_')}")) for o in range(5)]; ids = np.concatenate([a["row_id"] for a in z]); order = np.argsort(ids); ids = ids[order]
        if not np.array_equal(ids, fold.index.values): raise RuntimeError("pooled pilot predictions do not cover the development rows exactly once")
        return np.concatenate([a["score"] for a in z])[order]
    yy = y.values; W = S.group_bootstrap_weights(grp.values, B, streams["weights"]); idx = S.draw_resample(B, 10, streams["draws"]); models = ["lr", "rf", "xgb"]
    conds = ["clean", "rand:0.20", "group:counts", "group:durations", "group:analytics_bounce_exit"]; ap = {}
    for m in models:
        for c in conds:
            sc = np.stack([pool(m, f"rand:0.20:s{k:02d}") for k in range(10)]) if c == "rand:0.20" else pool(m, c)
            ap[(m, c)] = S.condition_ap(yy, sc, W, idx if c == "rand:0.20" else None)
    clean = {m: ap[(m, "clean")][0] for m in models}; pairs = []
    for a, b in PAIRS: pairs.append((a, b) if clean[a] >= clean[b] else (b, a))
    dcl = np.array([ap[(a, "clean")][0] - ap[(b, "clean")][0] for a, b in pairs]); dclb = np.column_stack([ap[(a, "clean")][1] - ap[(b, "clean")][1] for a, b in pairs])
    dc = np.array([[ap[(a, c)][0] - ap[(b, c)][0] for c in conds[1:]] for a, b in pairs]); dcb = np.stack([np.column_stack([ap[(a, c)][1] - ap[(b, c)][1] for c in conds[1:]]) for a, b in pairs], axis=1)
    delta = cfg["margins_fixed"]["delta_eq_pairwise_AP"]; cells, ints, crit, nv = S.h1_analysis(dcl, dclb, dc, dcb, delta)
    out = {"label": "DEVELOPMENT precision analysis (pooled nested outer-fold predictions); exploratory; margins unchanged", "B": B, "n": int(len(yy)), "pairs_oriented_a_ge_b": [list(p) for p in pairs], "conditions": conds[1:], "critical": crit, "n_valid_replicates": nv,
           "ap": {f"{m}|{c}": ap[(m, c)][0] for (m, c) in ap}, "ap_se": {f"{m}|{c}": float(np.std(ap[(m, c)][1], ddof=1)) for (m, c) in ap}, "A_clean": {"hat": dcl.tolist(), "lo": ints["A"][0].tolist(), "hi": ints["A"][1].tolist()},
           "B_corrupted": {"hat": dc.tolist(), "lo": ints["B"][0].tolist(), "hi": ints["B"][1].tolist()}, "C_change": {"lo": ints["C"][0].tolist(), "hi": ints["C"][1].tolist()}, "cells": {f"{a}|{b}|{conds[1:][k]}": cells[(p, k)] for p, (a, b) in enumerate(pairs) for k in range(4)}}
    out["smallest_resolvable_difference_ap"] = {"A_clean": [float(crit["A"] * np.std(dclb[:, p], ddof=1)) for p in range(3)], "B_corrupted": np.round(crit["B"] * np.std(dcb, axis=0, ddof=1), 5).tolist(), "C_change": "see C_change intervals (half-width)"}
    try: out["verdict_development_only"] = S.h1_verdict(cells)
    except Exception as e: out["verdict_development_only"] = f"not computed: {e}"
    save_json(path, out)
