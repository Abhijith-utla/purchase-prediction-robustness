"""Phase 09 final execution lock, authorization, prediction runner and prediction commitment (NO label access anywhere in this module).
The module contains no code that opens a labels file; the scorer (src/ospi_score.py) is the only code that reads labels and it runs only under the human custodian.
All paths come from a Cfg so synthetic end-to-end tests exercise exactly the same code on a temporary tree."""
import csv, glob, hashlib, io, json, os, platform, subprocess, sys, time
import numpy as np, pandas as pd
import ospi_pipeline as PL, ospi_corruption as K, ospi_stats as S, ospi_dev as D, ospi_runner as R
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_FILES = ["src/ospi_pipeline.py", "src/ospi_corruption.py", "src/ospi_stats.py", "src/ospi_runner.py", "src/ospi_dev.py", "src/ospi_final.py", "src/ospi_analysis.py", "src/ospi_score.py", "tools/ospi_canon.py", "tools/run_phase08.py", "tools/validate_manifest.py", "tools/build_manifest.py",
              "tools/build_final_lock.py", "tools/verify_final_lock.py", "tools/authorize_final.py", "tools/run_final_predictions.py", "tools/score_final.py", "tools/amend_lock.py", "tools/run_logged.py"]
ALLOWED_AMEND = ["src/ospi_score.py", "tools/score_final.py"]      # a post-failure lock amendment may change ONLY the scorer tooling (never anything that determines predictions)
CONFIG_FILES = ["configs/protocol_v1.json", "configs/phase04_search_space.json", "configs/phase05_corruption.json", "configs/phase06_statistics.json"]
DOC_FILES = ["phases/07/protocol.md", "phases/09/final_reporting_rules.md", "phases/09/failure_recovery.md", "phases/02/hypotheses.md", "phases/06/hypothesis_contrast_matrix.md", "phases/06/statistical_analysis_plan.md", "phases/06/metric_definitions.md", "phases/06/uncertainty_methodology.md"]
LEARNED = ["lr", "rf", "xgb"]; PANELS = ["NPV", "FULL"]
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def canon(o): return json.dumps(o, sort_keys=True, separators=(",", ":"), default=str).encode()
def jload(p):
    with open(p) as f: return json.load(f)
def slug(c): return c.replace(":", "_")
class Cfg:
    """Paths. Real defaults point at the repository; synthetic tests pass a temporary tree. `code_root` is where code/config/doc files are hashed (copied in tests so mutation tests never touch the repository)."""
    def __init__(self, root=ROOT, code_root=None, split_meta=None, split_manifest=None, dev_csv=None, features=None, manifest=None, synthetic=False):
        j = os.path.join; self.root = root; self.code_root = code_root or ROOT; self.synthetic = synthetic
        self.manifest = manifest or j(ROOT, "phases/07/experiment_manifest.csv"); self.split_meta = split_meta or j(ROOT, "data/splits/split_meta.json"); self.split_manifest = split_manifest or j(ROOT, "data/splits/split_manifest.csv")
        self.dev_csv = dev_csv or j(ROOT, "data/development/dev.csv"); self.features = features or j(root, "data/protected/test_features.csv")
        self.lock = j(root, "phases/09/final_lock.json"); self.fin_manifest = j(root, "phases/09/final_prediction_manifest.csv"); self.auth = j(root, "phases/09/human_authorization.json")
        self.pred_dir = j(root, "results/final_predictions"); self.pred_ledger = j(root, "results/ledger/final_predictions.jsonl"); self.commitment = j(self.pred_dir, "COMMITMENT.json")
        self.scores_dir = j(root, "results/final_scores"); self.dev_ledger = j(root, "results/ledger/phase08.jsonl")
def manifest_rows(cfg):
    with open(cfg.manifest, newline="") as f: return list(csv.DictReader(f))
def fin_rows(cfg): return [r for r in manifest_rows(cfg) if r["exp_id"].startswith("FIN.")]
def env_fingerprint():
    import sklearn, xgboost, scipy
    pf = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "platform": platform.platform(), "pip_freeze_sha256": sha_bytes(pf.encode())}
# ------------------------------------------------------------------ lock
def build_lock(cfg, validate_real=True):
    """Assemble the final execution lock from development-derived values and file fingerprints. Reads development data only (dev.csv for terciles)."""
    rows = manifest_rows(cfg); man = {r["exp_id"]: r for r in rows}; dev = lambda i: os.path.join(cfg.root, man[i]["artifact"]); st = jload(os.path.join(cfg.code_root, "configs/phase06_statistics.json"))
    auth_led, probs, _ = R.authoritative(cfg.dev_ledger, lambda i: dev(i) if i in man else "/nonexistent")
    if probs: raise RuntimeError("development ledger has problems: " + "; ".join(probs[:5]))
    lock = {"lock_version": 1, "protocol_id": jload(os.path.join(cfg.code_root, "configs/protocol_v1.json"))["protocol_id"], "status": "FINAL_EXECUTION_LOCK_PENDING_HUMAN_AUTHORIZATION", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    sel = {}; thr = {}
    for pn in PANELS:
        for m in ["dummy"] + LEARNED:
            s = D.load_json(dev(f"SELCFG.{pn}.{m}")); t = D.load_json(dev(f"THR.{pn}.{m}"))
            if m == "dummy" and t["threshold"] != 0.0: raise RuntimeError("Dummy threshold must be the predefined 0.0")
            sel[f"{pn}|{m}"] = {"config": s["selected_config"], "params": s["selected_params"], "selcfg_sha256": sha_file(dev(f"SELCFG.{pn}.{m}")), "mean_fold_ap": s["selected_mean_fold_ap"]}; thr[f"{pn}|{m}"] = {"threshold": t["threshold"], "thr_sha256": sha_file(dev(f"THR.{pn}.{m}"))}
    o = D.load_json(dev("ORIENT.NPV")); pairs = [[v["a"], v["b"]] for k, v in o["orientation"].items()]
    fit = {}
    for i, r in man.items():
        if i.startswith("FITF."):
            p = dev(i); h = sha_file(p)
            if i not in auth_led or auth_led[i]["artifact_sha256"] != h: raise RuntimeError(f"fitted pipeline {i} does not match its authoritative ledger hash")
            fit[i] = {"path": r["artifact"], "sha256": h, "panel": r["panel"], "model": r["model"], "treatment": r["treatment"]}
    if len(fit) != 18: raise RuntimeError("expected 18 fitted pipelines")
    meta = jload(cfg.split_meta)
    lock["selected"] = sel; lock["thresholds"] = thr; lock["orientation"] = {"pairs": pairs, "orient_sha256": sha_file(dev("ORIENT.NPV")), "basis": "development nested pooled outer-fold clean AP (NPV), a = higher"}; lock["fitted_pipelines"] = fit
    lock["dataset"] = {k: meta[k] for k in ("raw_sha256", "dev_csv_sha256", "manifest_sha256", "vault_test_features_sha256", "vault_test_labels_sha256", "n_dev", "n_test")}; lock["dataset"]["split_manifest_file_sha256"] = sha_file(cfg.split_manifest)
    lock["code"] = {f: sha_file(os.path.join(cfg.code_root, f)) for f in CODE_FILES if os.path.exists(os.path.join(cfg.code_root, f))}; lock["configs"] = {f: sha_file(os.path.join(cfg.code_root, f)) for f in CONFIG_FILES}; lock["docs"] = {f: sha_file(os.path.join(cfg.code_root, f)) for f in DOC_FILES}
    lock["freeze_records"] = {f: sha_file(os.path.join(cfg.code_root, f)) for f in ("phases/07/freeze_record.json", "phases/07/freeze_record_v1.json", "phases/07/freeze_record_v2.json") if os.path.exists(os.path.join(cfg.code_root, f))}; lock["environment"] = env_fingerprint()
    import validate_manifest as _V
    lock["decisions_sha256_D0063_D0092"] = _V.frozen_decisions_sha(63, 92); lock["dataset"]["split_meta_file_sha256"] = sha_file(cfg.split_meta); lock["dataset"]["dev_csv_file_sha256"] = sha_file(cfg.dev_csv)
    lock["phase08"] = {"ledger_sha256": sha_file(cfg.dev_ledger), "manifest_sha256": sha_file(cfg.manifest)}
    fr = [r for r in rows if r["exp_id"].startswith("FIN.")]
    if len(fr) != 1440: raise RuntimeError("final prediction manifest must have 1,440 rows")
    os.makedirs(os.path.dirname(cfg.fin_manifest), exist_ok=True)
    with open(cfg.fin_manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fr[0].keys())); w.writeheader(); w.writerows(fr)
    lock["final_prediction_manifest"] = {"path": os.path.relpath(cfg.fin_manifest, cfg.root), "sha256": sha_file(cfg.fin_manifest), "n_rows": len(fr), "by_tier": {t: sum(r["tier"] == t for r in fr) for t in ("core", "secondary", "appendix")}}
    pr = pd.read_csv(cfg.dev_csv, usecols=["ProductRelated"])["ProductRelated"].values; c = np.quantile(pr, [1 / 3, 2 / 3])
    lock["analysis"] = {"B": st["resampling"]["B"], "streams": st["resampling"]["streams"], "margins": st["margins_fixed"], "min_valid_fraction": st["resampling"]["bootstrap_validity"]["min_valid_fraction"], "min_valid_absolute": st["resampling"]["bootstrap_validity"]["min_valid_absolute"], "dev_productrelated_tercile_cutoffs": [float(c[0]), float(c[1])], "n_mask_draws": 10, "primary_conditions_NPV": ["rand:0.20", "group:counts", "group:durations", "group:analytics_bounce_exit"]}
    lock["rules"] = {"no_post_test_tuning": "predictions are immutable once committed; no model, threshold, orientation, margin, condition, seed or analysis rule may change after test features are released", "interpretation": "phases/09/final_reporting_rules.md", "post_reveal_analyses": "exploratory and labelled as such"}
    lock["final_test_authorized"] = False; lock["lock_sha256"] = sha_bytes(canon({k: v for k, v in lock.items() if k not in ("lock_sha256", "final_test_authorized", "status")}))
    os.makedirs(os.path.dirname(cfg.lock), exist_ok=True)
    with open(cfg.lock, "w") as f: json.dump(lock, f, indent=1, sort_keys=True)
    return lock
def verify_lock(cfg, check_freeze=True):
    """Recompute every fingerprint named in the lock; returns a list of problems (empty = valid)."""
    if not os.path.exists(cfg.lock): return ["no final lock"]
    L = jload(cfg.lock); E = []; body = {k: v for k, v in L.items() if k not in ("lock_sha256", "final_test_authorized", "status")}
    if sha_bytes(canon(body)) != L.get("lock_sha256"): E.append("lock content hash mismatch (lock edited)")
    for grp, root in (("code", cfg.code_root), ("configs", cfg.code_root), ("docs", cfg.code_root), ("freeze_records", cfg.code_root)):
        for f, h in L[grp].items():
            p = os.path.join(root, f)
            if not os.path.exists(p) or sha_file(p) != h: E.append(f"{grp} file changed or missing: {f}")
    for i, v in L["fitted_pipelines"].items():
        p = os.path.join(cfg.root, v["path"])
        if not os.path.exists(p) or sha_file(p) != v["sha256"]: E.append(f"fitted pipeline changed or missing: {i}")
    for k, v in L["selected"].items():
        pn, m = k.split("|"); p = os.path.join(cfg.root, "results/dev/selection", f"SELCFG.{pn}.{m}.json")
        if not os.path.exists(p) or sha_file(p) != v["selcfg_sha256"]: E.append(f"selection record changed: {k}")
    for k, v in L["thresholds"].items():
        pn, m = k.split("|"); p = os.path.join(cfg.root, "results/dev/thresholds", f"THR.{pn}.{m}.json")
        if not os.path.exists(p) or sha_file(p) != v["thr_sha256"]: E.append(f"threshold record changed: {k}")
    p = os.path.join(cfg.root, "results/dev/orientation_NPV.json")
    if not os.path.exists(p) or sha_file(p) != L["orientation"]["orient_sha256"]: E.append("orientation record changed")
    meta = jload(cfg.split_meta)
    for k in ("raw_sha256", "dev_csv_sha256", "manifest_sha256", "vault_test_features_sha256", "vault_test_labels_sha256"):
        if meta[k] != L["dataset"][k]: E.append(f"split metadata differs from lock: {k}")
    if sha_file(cfg.split_manifest) != L["dataset"]["split_manifest_file_sha256"]: E.append("split manifest file changed")
    if sha_file(cfg.manifest) != L["phase08"]["manifest_sha256"] or sha_file(cfg.dev_ledger) != L["phase08"]["ledger_sha256"]: E.append("experiment manifest or development ledger changed")
    fm = L["final_prediction_manifest"]
    if not os.path.exists(cfg.fin_manifest) or sha_file(cfg.fin_manifest) != fm["sha256"]: E.append("final prediction manifest changed")
    else:
        with open(cfg.fin_manifest, newline="") as f: fr = list(csv.DictReader(f))
        ids = [r["exp_id"] for r in fr]
        if len(fr) != 1440 or len(set(ids)) != 1440 or any(not i.startswith("FIN.") for i in ids) or any(r["test_access"] != "yes" for r in fr): E.append("final prediction manifest is not exactly 1,440 unique FIN rows")
        if {r["exp_id"] for r in manifest_rows(cfg) if r["exp_id"].startswith("FIN.")} != set(ids): E.append("final manifest differs from the experiment manifest")
    if sha_file(cfg.dev_csv) != L["dataset"]["dev_csv_file_sha256"] or sha_file(cfg.split_meta) != L["dataset"]["split_meta_file_sha256"]: E.append("development csv or split metadata file changed")
    if not cfg.synthetic:
        import validate_manifest as _V
        if _V.frozen_decisions_sha(63, 92) != L["decisions_sha256_D0063_D0092"]: E.append("frozen decision rows changed")
    cur = env_fingerprint()
    for k in ("python", "numpy", "pandas", "scipy", "sklearn", "xgboost", "pip_freeze_sha256"):
        if cur[k] != L["environment"][k]: E.append(f"environment differs: {k}")
    if check_freeze and not cfg.synthetic:
        import validate_manifest as V
        for e in V.freeze_checks(os.path.join(cfg.code_root, "phases/07/freeze_record.json")): E.append("freeze record: " + e)
    return E
def lock_sha(cfg): return jload(cfg.lock)["lock_sha256"]
def amendment_errors(cfg, commitment_lock_sha):
    """A commitment made under lock L0 stays valid under an amended lock L1 only if the human-approved amendment (written BEFORE any scorer rerun, no completed results) differs from L0 exclusively in the fingerprints of the scorer tooling files."""
    ap = os.path.join(cfg.root, "phases/09/lock_amendment.json"); orig_p = os.path.join(cfg.root, "phases/09/final_lock_original.json")
    if not os.path.exists(ap) or not os.path.exists(orig_p): return ["lock differs from the commitment's lock and no amendment exists"]
    a = jload(ap); o = jload(orig_p); n = jload(cfg.lock); E = []
    if o["lock_sha256"] != commitment_lock_sha or a.get("original_lock_sha256") != commitment_lock_sha: E.append("amendment does not start from the commitment's lock")
    if a.get("new_lock_sha256") != n["lock_sha256"] or a.get("human_approved") is not True or not a.get("reason"): E.append("amendment is not bound to the current lock, not human-approved, or has no reason")
    if os.path.exists(os.path.join(cfg.scores_dir, "REVEAL_RECORD.json")): E.append("scoring already completed; no amendment may apply")
    for k in set(o) | set(n):
        if k in ("lock_sha256", "created_utc", "status", "final_test_authorized"): continue
        if k == "code":
            for f in set(o["code"]) | set(n["code"]):
                if o["code"].get(f) != n["code"].get(f) and f not in ALLOWED_AMEND: E.append(f"amendment changes a file outside the scorer tooling: {f}")
        elif o.get(k) != n.get(k): E.append(f"amendment changes locked content: {k}")
    return E
def amend_lock(cfg, reason):
    """Human-approved lock amendment after a scorer failure that happened AFTER the commitment: rebuilds the lock, which may differ from the commitment's lock only in the scorer tooling files (ALLOWED_AMEND). Refused when scoring already completed. No prediction is touched."""
    import shutil
    if not os.path.exists(cfg.commitment): raise RuntimeError("no prediction commitment to amend against")
    if os.path.exists(os.path.join(cfg.scores_dir, "REVEAL_RECORD.json")): raise RuntimeError("scoring already completed; amendments are not allowed")
    if not reason: raise RuntimeError("an amendment needs a written reason")
    c = jload(cfg.commitment); orig = os.path.join(cfg.root, "phases/09/final_lock_original.json"); ap = os.path.join(cfg.root, "phases/09/lock_amendment.json"); backup = None
    if not os.path.exists(orig):
        if jload(cfg.lock)["lock_sha256"] != c["lock_sha256"]: raise RuntimeError("current lock is not the commitment's lock")
        shutil.copy(cfg.lock, orig)
    backup = open(cfg.lock, "rb").read(); old_amend = open(ap, "rb").read() if os.path.exists(ap) else None
    build_lock(cfg); n = jload(cfg.lock)
    a = {"original_lock_sha256": c["lock_sha256"], "new_lock_sha256": n["lock_sha256"], "reason": reason, "human_approved": True, "allowed_changes": ALLOWED_AMEND, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "changed_code_files": sorted(f for f in set(jload(orig)["code"]) | set(n["code"]) if jload(orig)["code"].get(f) != n["code"].get(f))}
    with open(ap, "w") as f: json.dump(a, f, indent=1, sort_keys=True)
    E = amendment_errors(cfg, c["lock_sha256"])
    if E:
        open(cfg.lock, "wb").write(backup)
        if old_amend is None: os.remove(ap)
        else: open(ap, "wb").write(old_amend)
        raise RuntimeError("amendment refused: " + "; ".join(E[:4]))
    return a
# ------------------------------------------------------------------ human authorization
def check_authorization(cfg):
    """The prediction batch requires a human-created authorization bound to the exact lock hash."""
    if not os.path.exists(cfg.auth): return ["no human authorization file (the custodian must run tools/authorize_final.py)"]
    a = jload(cfg.auth); E = []
    if a.get("lock_sha256") != lock_sha(cfg): E.append("authorization is for a different lock")
    if a.get("authorized_by") != "human custodian" or "predictions" not in a.get("scope", ""): E.append("authorization scope invalid")
    return E
# ------------------------------------------------------------------ test features
def load_features(cfg, lock):
    """Verify the exported test-feature file against the registered hash, schema, ids and order; returns X indexed by row_id (FULL columns, raw values)."""
    if not os.path.exists(cfg.features): raise RuntimeError("test features file missing")
    if sha_file(cfg.features) != lock["dataset"]["vault_test_features_sha256"]: raise RuntimeError("test feature file hash differs from the registered split")
    df = pd.read_csv(cfg.features, dtype={"Weekend": str})
    cols = ["row_id"] + PL.PANELS["FULL"]
    if set(df.columns) != set(cols) or len(df.columns) != len(cols): raise RuntimeError(f"unexpected feature schema (label column or missing feature?): {list(df.columns)}")
    man = pd.read_csv(cfg.split_manifest); tid = np.sort(man[man.partition == "test"].row_id.values)
    if df.row_id.duplicated().any() or not np.array_equal(df.row_id.values, tid): raise RuntimeError("test row ids/order differ from the registered split (must be the registered test ids in ascending order)")
    if len(df) != lock["dataset"]["n_test"]: raise RuntimeError("wrong number of test rows")
    X = df[PL.PANELS["FULL"]].copy(); X.index = pd.Index(df.row_id.values, name="row_id")
    if X.isna().any().any(): raise RuntimeError("raw test features must be complete (corruption is applied by the registered masks only)")
    return X
# ------------------------------------------------------------------ masks (labels never used)
def build_mask(cond, panel, ids, features=""):
    if cond.startswith("subset:"): return K.subset_outage_mask(ids, panel, features.split("|"))
    return D.mask_for(cond, panel, ids)
def check_mask_pairing(masks):
    """Shared features across panels must carry identical masks (same session, same feature, same condition)."""
    bad = []
    for (pn, c), m in masks.items():
        if pn != "FULL" or ("NPV", c) not in masks or m is None or c.startswith("subset:"): continue      # O1 subset ids enumerate different subsets per panel (explicit feature lists), so only random/group masks are shared
        n = masks[("NPV", c)]
        if n is None: continue
        for col in n.columns:
            if col in m.columns and not np.array_equal(n[col].values, m[col].values): bad.append((c, col))
    return bad
# ------------------------------------------------------------------ prediction batch
def run_predictions(cfg, log=print):
    lock = jload(cfg.lock); E = verify_lock(cfg) + check_authorization(cfg)
    if E: raise RuntimeError("final lock/authorization invalid: " + "; ".join(E[:5]))
    if os.path.exists(os.path.join(cfg.scores_dir, "REVEAL_STARTED.json")): raise RuntimeError("labels were already accessed: predictions may no longer be created or changed")
    if os.path.exists(cfg.commitment):               # after a commitment nothing may be rewritten: verify and return the existing commitment
        E = verify_commitment(cfg, None, check_git=False)
        if E: raise RuntimeError("a prediction commitment exists but does not verify: " + "; ".join(E[:5]))
        log("commitment already exists and verifies; nothing was written"); return jload(cfg.commitment)
    X = load_features(cfg, lock); ids = X.index.values; rows = fin_rows(cfg); os.makedirs(os.path.join(cfg.pred_dir, "masks"), exist_ok=True)
    masks = {}; mrec = {}
    for r in rows:
        k = (r["panel"], r["condition_id"])
        if k not in masks:
            masks[k] = build_mask(r["condition_id"], r["panel"], ids, r["features"])
    bad = check_mask_pairing(masks)
    if bad: raise RuntimeError(f"unpaired masks across panels: {bad[:3]}")
    for (pn, c), m in masks.items():
        if m is None: continue
        info = K.realized_summary(m); info.update({"condition_id": c, "panel": pn, "n_rows": int(len(m)), "rid_sha256": m.attrs["rid_sha"]})
        p = os.path.join(cfg.pred_dir, "masks", f"{pn}__{slug(c)}.npz"); D.save_npz(p, mask=np.packbits(m.values.astype(np.uint8), axis=None), shape=np.array(m.shape), columns=np.array(list(m.columns)), row_id=ids.astype(np.int64)); info["mask_file_sha256"] = sha_file(p); mrec[f"{pn}|{c}"] = info
    D.save_json(os.path.join(cfg.pred_dir, "masks", "MASK_RECORDS.json"), mrec)
    led = R.read_ledger(cfg.pred_ledger); pipes = {}; done = skipped = 0; code_sha = sha_bytes(canon(lock["code"]))
    for r in rows:
        key = (r["panel"], r["model"], r["treatment"]); fid = f"FITF.{r['panel']}.{r['model']}.{r['treatment']}"; fv = lock["fitted_pipelines"][fid]
        out = os.path.join(cfg.root, r["artifact"]); ck = sha_bytes(canon({"lock": lock["lock_sha256"], "features": lock["dataset"]["vault_test_features_sha256"], "spec": r["spec_sha256"]}))
        if R.is_cached(led.get(r["exp_id"]), ck, out): skipped += 1; continue
        if key not in pipes:
            p = os.path.join(cfg.root, fv["path"])
            if sha_file(p) != fv["sha256"]: raise RuntimeError(f"fitted pipeline hash differs from the lock: {fid}")
            import joblib; pipes[key] = joblib.load(p)["pipeline"]
        Xe = X[PL.PANELS[r["panel"]]]; mk = masks[(r["panel"], r["condition_id"])]
        if mk is not None: Xe = K.apply_mask(Xe, mk)
        s = pipes[key].predict_proba(Xe)[:, 1]
        if s.shape != (len(ids),) or not np.isfinite(s).all() or s.min() < 0 or s.max() > 1: raise RuntimeError(f"invalid predictions for {r['exp_id']}")
        D.save_npz(out, row_id=ids.astype(np.int64), score=s.astype(np.float64)); R.append_ledger(cfg.pred_ledger, {"exp_id": r["exp_id"], "status": "DONE", "artifact_sha256": sha_file(out), "cache_key": ck, "upstream_artifact_sha256": {fid: fv["sha256"]}}); done += 1
    log(f"predictions: {done} written, {skipped} already complete")
    return commit_predictions(cfg)
def completeness_final(cfg):
    """Every one of the 1,440 expected artifacts has exactly one authoritative verified result built from the locked pipelines; nothing unexpected on disk."""
    import validate_manifest as V
    lock = jload(cfg.lock); rows = fin_rows(cfg); old = V.ROOT; V.ROOT = cfg.root
    try: E = V.completeness(rows, cfg.pred_ledger, ["core", "secondary", "appendix"])
    finally: V.ROOT = old
    auth, probs, _ = R.authoritative(cfg.pred_ledger, lambda i: os.path.join(cfg.root, {r["exp_id"]: r["artifact"] for r in rows}.get(i, "x/none")))
    for i, e in auth.items():
        fid = [r["depends_on"] for r in rows if r["exp_id"] == i]
        if fid and e["upstream_artifact_sha256"].get(fid[0]) != lock["fitted_pipelines"][fid[0]]["sha256"]: E.append(f"STALE {i}: not produced by the locked pipeline")
    expected = {os.path.normpath(os.path.join(cfg.root, r["artifact"])) for r in rows}
    for p in glob.glob(os.path.join(cfg.pred_dir, "*.npz")):
        if os.path.normpath(p) not in expected: E.append(f"UNEXPECTED prediction file {os.path.basename(p)}")
    return E
def commit_predictions(cfg):
    """Prediction commitment: complete and verified artifacts + their hashes, written BEFORE any label contact. No metric is computed here."""
    E = completeness_final(cfg)
    if E: raise RuntimeError("prediction set incomplete or inconsistent: " + "; ".join(E[:8]))
    lock = jload(cfg.lock); rows = fin_rows(cfg); preds = {r["exp_id"]: sha_file(os.path.join(cfg.root, r["artifact"])) for r in rows}
    mr = D.load_json(os.path.join(cfg.pred_dir, "masks", "MASK_RECORDS.json"))
    c = {"status": "PREDICTIONS_COMMITTED_NO_LABELS_ACCESSED", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "lock_sha256": lock["lock_sha256"], "test_features_sha256": lock["dataset"]["vault_test_features_sha256"], "n_predictions": len(preds), "predictions": preds,
         "mask_records_sha256": sha_file(os.path.join(cfg.pred_dir, "masks", "MASK_RECORDS.json")), "mask_fingerprints": {k: v["fingerprint"] for k, v in mr.items()}, "mask_files": {k: v["mask_file_sha256"] for k, v in mr.items()}, "metrics_computed": False, "labels_accessed": False}
    if os.path.exists(cfg.commitment):                      # a commitment is immutable: identical content is idempotent, anything else is refused
        old = jload(cfg.commitment)
        if all(old.get(k) == c[k] for k in ("lock_sha256", "predictions", "mask_records_sha256", "mask_fingerprints", "mask_files", "test_features_sha256")): return old
        raise RuntimeError("a different prediction commitment already exists; predictions cannot be re-committed")
    c["commitment_sha256"] = sha_bytes(canon({k: v for k, v in c.items() if k != "commitment_sha256"}))
    with open(cfg.commitment, "w") as f: json.dump(c, f, indent=1, sort_keys=True)
    return c
def verify_commitment(cfg, expected_sha=None, check_git=True):
    """Used by the scorer: re-hash every committed artifact and mask; compare with the lock; optionally require that the commitment is checked in to git and the prediction directory is clean."""
    E = []
    if not os.path.exists(cfg.commitment): return ["no prediction commitment"]
    c = jload(cfg.commitment); lock = jload(cfg.lock)
    if sha_bytes(canon({k: v for k, v in c.items() if k != "commitment_sha256"})) != c["commitment_sha256"]: E.append("commitment content altered")
    if expected_sha and c["commitment_sha256"] != expected_sha: E.append("commitment hash differs from the value supplied by the custodian")
    if c["lock_sha256"] != lock["lock_sha256"]: E += amendment_errors(cfg, c["lock_sha256"])
    rows = fin_rows(cfg)
    if set(c["predictions"]) != {r["exp_id"] for r in rows} or c["n_predictions"] != 1440: E.append("committed experiment set differs from the 1,440-row manifest")
    for r in rows:
        p = os.path.join(cfg.root, r["artifact"])
        if not os.path.exists(p): E.append(f"missing prediction {r['exp_id']}")
        elif sha_file(p) != c["predictions"].get(r["exp_id"]): E.append(f"prediction altered after commitment {r['exp_id']}")
    E += completeness_final(cfg)
    mp = os.path.join(cfg.pred_dir, "masks", "MASK_RECORDS.json")
    if not os.path.exists(mp) or sha_file(mp) != c["mask_records_sha256"]: E.append("mask records altered")
    mr = jload(mp) if os.path.exists(mp) else {}
    for k, h in c["mask_files"].items():
        pn, cond = k.split("|"); q = os.path.join(cfg.pred_dir, "masks", f"{pn}__{slug(cond)}.npz")
        if not os.path.exists(q) or sha_file(q) != h: E.append(f"mask file altered or missing: {k}")
    allowed_masks = {f"{k.split('|')[0]}__{slug(k.split('|')[1])}.npz" for k in c["mask_files"]} | {"MASK_RECORDS.json"}
    for q in glob.glob(os.path.join(cfg.pred_dir, "masks", "*")):
        if os.path.basename(q) not in allowed_masks: E.append(f"UNEXPECTED mask-directory file {os.path.basename(q)}")
    if check_git:
        rel = os.path.relpath(cfg.pred_dir, cfg.root)
        tracked = subprocess.run(["git", "-C", cfg.root, "ls-files", "--error-unmatch", os.path.join(rel, "COMMITMENT.json")], capture_output=True)
        dirty = subprocess.run(["git", "-C", cfg.root, "status", "--porcelain", "--", rel, os.path.relpath(cfg.pred_ledger, cfg.root)], capture_output=True, text=True).stdout.strip()
        if tracked.returncode != 0: E.append("commitment is not checked in to git (checkpoint it before the vault is opened)")
        if dirty: E.append("prediction directory or ledger has uncommitted changes")
    return E
