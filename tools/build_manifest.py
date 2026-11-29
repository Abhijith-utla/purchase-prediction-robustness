#!/usr/bin/env python3
"""Build the Phase 07 experiment manifest from configs/protocol_v1.json (rules only; no data is read, nothing is trained).
Writes phases/07/experiment_manifest.csv (one row per expected experiment, stable ids) and, with --freeze, phases/07/freeze_record.json (SHA-256 of every frozen file and environment versions).
Phase 08 values (selected configs, thresholds, orientation) are NOT inputs: rows only name the tasks that will produce them."""
import csv, hashlib, itertools, json, os, platform, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tools"))
def _jl(p):
    with open(p) as _f: return json.load(_f)
P = _jl(os.path.join(ROOT, "configs", "protocol_v1.json"))
COLS = ["exp_id", "kind", "tier", "stage", "executable_in", "test_access", "optional", "fallback_droppable", "model", "panel", "treatment", "condition_id", "features", "fold", "inner_fold", "config_idx", "seed", "depends_on", "artifact", "spec_sha256"]
IMPL_FILES = ["src/ospi_dev.py", "tools/run_phase08.py"]   # Phase 08 implementation of the frozen rules (fixed before any development training)
SLUG = lambda c: c.replace(":", "_")
def sha(b): return hashlib.sha256(b).hexdigest()
def file_sha(rel): return sha(open(os.path.join(ROOT, rel), "rb").read())
def conditions(panel):
    """All evaluation conditions of a panel: (condition_id, features-or-empty, tier_for_base_treatment)."""
    C = P["conditions"]; out = [("clean", "", "core")]
    for lv in [0.05, 0.1, 0.2, 0.4]:
        for s in C["random_seed_indices"]: out.append((f"rand:{lv:.2f}:s{s:02d}", "", "core" if (panel == "NPV" and lv == 0.2) else "secondary"))
    for g in C["group_outages"][panel]: out.append((f"group:{g}", "", "core" if panel == "NPV" else "secondary"))
    if panel == "FULL": out = [(c, f, "secondary") for c, f, _ in out]
    return out
def o1(panel):
    import ospi_corruption as K
    out = []
    for k in P["conditions"]["o1_sizes"][panel]:
        for d, sub in enumerate(K.all_subsets(panel, k)): out.append((f"subset:k{k}:d{d:02d}", "|".join(sub)))
    return out
def row(**kw):
    r = {c: "" for c in COLS}; r.update(kw)
    for k in ("test_access", "optional", "fallback_droppable"): r[k] = "yes" if r[k] in (True, "yes") else "no"
    r["depends_on"] = ";".join(r["depends_on"]) if isinstance(r["depends_on"], (list, tuple)) else r["depends_on"]
    r = {k: str(v) for k, v in r.items()}; core = {k: v for k, v in r.items() if k != "spec_sha256"}; r["spec_sha256"] = sha(json.dumps(core, sort_keys=True).encode()); return r
def build():
    D = P["design"]; R = []; panels = D["panels"]; models = D["models"]; learned = D["learned_models"]; nf = D["folds"]; ncfg = D["n_configs_per_learned_model"]
    ncf = lambda m: ncfg if m != "dummy" else 1
    seed = D["model_seed"]
    # stage 1: selection fits (clean AP, 5 folds), stored OOF predictions
    for pn in panels:
        for m in models:
            for c in range(ncf(m)):
                for f in range(nf):
                    i = f"SEL.{pn}.{m}.base.c{c:02d}.f{f}"; R.append(row(exp_id=i, kind="fit_predict", tier="dev_mandatory", stage="1_selection", executable_in="phase08", model=m, panel=pn, treatment="base", condition_id="clean", fold=f, config_idx=c, seed=seed, artifact=f"results/dev/selection/{i}.npz"))
        for m in models:
            R.append(row(exp_id=f"SELCFG.{pn}.{m}", kind="select_config", tier="dev_mandatory", stage="1_selection", executable_in="phase08", model=m, panel=pn, treatment="base", condition_id="clean", depends_on=[f"SEL.{pn}.{m}.base.c{c:02d}.f{f}" for c in range(ncf(m)) for f in range(nf)], artifact=f"results/dev/selection/SELCFG.{pn}.{m}.json"))
    # stage 1 thresholds (derived, no test data)
    for pn in panels:
        for m in models:
            R.append(row(exp_id=f"THR.{pn}.{m}", kind="threshold", tier="dev_mandatory", stage="1_selection", executable_in="phase08", model=m, panel=pn, treatment="base", condition_id="clean", depends_on=[f"SELCFG.{pn}.{m}"], artifact=f"results/dev/thresholds/THR.{pn}.{m}.json"))
    # stage 2: nested CV
    for pn in panels:
        drop = pn == "FULL"
        for m in models:
            for o in range(nf):
                inner = [f for f in range(nf) if f != o]
                deps = [f"NIN.{pn}.{m}.o{o}.i{i}.c{c:02d}" for c in range(ncf(m)) for i in inner] if m != "dummy" else []
                if m != "dummy":
                    for i in inner:
                        for c in range(ncfg):
                            x = f"NIN.{pn}.{m}.o{o}.i{i}.c{c:02d}"; R.append(row(exp_id=x, kind="fit_predict", tier="dev_mandatory", stage="2_nested", executable_in="phase08", fallback_droppable=drop, model=m, panel=pn, treatment="base", condition_id="clean", fold=o, inner_fold=i, config_idx=c, seed=seed, artifact=f"results/dev/nested/{x}.npz"))
                x = f"NOUT.{pn}.{m}.o{o}"; R.append(row(exp_id=x, kind="fit_predict", tier="dev_mandatory", stage="2_nested", executable_in="phase08", fallback_droppable=drop, model=m, panel=pn, treatment="base", condition_id="clean", fold=o, seed=seed, depends_on=deps, artifact=f"results/dev/nested/{x}.npz"))
    R.append(row(exp_id="ORIENT.NPV", kind="orientation", tier="dev_mandatory", stage="2_nested", executable_in="phase08", panel="NPV", treatment="base", condition_id="clean", depends_on=[f"NOUT.NPV.{m}.o{o}" for m in learned for o in range(nf)], artifact="results/dev/orientation_NPV.json"))
    # dev pilots: nested outer-fold models under the primary NPV conditions (mandatory) / FULL conditions (optional)
    for pn, opt in (("NPV", False), ("FULL", True)):
        conds = [c for c in conditions(pn) if (c[0] == "clean" or c[0].startswith("rand:0.20") or c[0].startswith("group:"))]
        for m in models:
            for o in range(nf):
                for cid, feat, _ in conds:
                    x = f"DPILOT.{pn}.{m}.o{o}.{SLUG(cid)}"; R.append(row(exp_id=x, kind="predict_masked", tier="dev_optional" if opt else "dev_mandatory", stage="2_nested", executable_in="phase08", optional=opt, fallback_droppable=(pn == "FULL"), model=m, panel=pn, treatment="base", condition_id=cid, fold=o, depends_on=[f"NOUT.{pn}.{m}.o{o}"], artifact=f"results/dev/pilot/{x}.npz"))
    R.append(row(exp_id="PREC.NPV", kind="precision_analysis", tier="dev_mandatory", stage="2_nested", executable_in="phase08", panel="NPV", treatment="base", depends_on=[x["exp_id"] for x in R if x["exp_id"].startswith("DPILOT.NPV.") and x["model"] in learned], artifact="results/dev/precision_NPV.json"))
    # optional training-seed diagnostic
    for pn in panels:
        for m in ("rf", "xgb"):
            for s in range(1001, 1006):
                for o in range(nf):
                    x = f"SEED.{pn}.{m}.s{s}.o{o}"; R.append(row(exp_id=x, kind="fit_predict", tier="dev_optional", stage="2_nested", executable_in="phase08", optional=True, model=m, panel=pn, treatment="base", condition_id="clean", fold=o, seed=s, depends_on=[f"SELCFG.{pn}.{m}"], artifact=f"results/dev/seed/{x}.npz"))
    # stage 3a: final refits on all development rows
    for tr, ms in D["treatment_models"].items():
        for pn in panels:
            for m in ms:
                x = f"FITF.{pn}.{m}.{tr}"; R.append(row(exp_id=x, kind="final_refit", tier="dev_mandatory", stage="3a_final_refit", executable_in="phase08", model=m, panel=pn, treatment=tr, condition_id="", seed=seed, depends_on=[f"SELCFG.{pn}.{m}"], artifact=f"results/dev/final_models/{x}.joblib"))
    # stage 3b: final prediction artifacts (protected test partition; only after the human-authorised lock)
    o1c = {pn: o1(pn) for pn in panels}
    for tr, ms in D["treatment_models"].items():
        for pn in panels:
            for m in ms:
                items = [(c, f, t if tr == "base" else "appendix") for c, f, t in conditions(pn)]
                for cid, feat, tier in items:
                    x = f"FIN.{pn}.{m}.{tr}.{SLUG(cid)}"; R.append(row(exp_id=x, kind="predict_masked", tier=tier, stage="3b_final_batch", executable_in="final_batch", test_access=True, model=m, panel=pn, treatment=tr, condition_id=cid, features=feat, seed=seed, depends_on=[f"FITF.{pn}.{m}.{tr}"], artifact=f"results/final_predictions/{x}.npz"))
                if m in learned and tr == "base":          # O1 for the three learned models, primary pipelines only
                    for cid, feat in o1c[pn]:
                        x = f"FIN.{pn}.{m}.{tr}.{SLUG(cid)}"; R.append(row(exp_id=x, kind="predict_masked", tier="appendix", stage="3b_final_batch", executable_in="final_batch", test_access=True, model=m, panel=pn, treatment=tr, condition_id=cid, features=feat, seed=seed, depends_on=[f"FITF.{pn}.{m}.{tr}"], artifact=f"results/final_predictions/{x}.npz"))
    return R
def env_versions():
    import numpy, pandas, scipy, sklearn, xgboost
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "platform": platform.platform()}
def freeze_record(manifest_path):
    files = [P["references"][k] for k in ("search_space", "corruption", "statistics", "split_manifest", "split_meta")] + P["references"]["code"] + P["references"]["docs"] + IMPL_FILES + ["configs/protocol_v1.json", manifest_path, "tests/test_phase07_protocol.py", "tests/test_phase06_stats.py", "phases/07/phase08_execution_plan.md"]
    return {"protocol_id": P["protocol_id"], "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(), "status": "METHODOLOGICAL_FREEZE_PENDING_HUMAN_APPROVAL",
            "supersedes_record_sha256": (file_sha("phases/07/freeze_record_v1.json") if os.path.exists(os.path.join(ROOT, "phases/07/freeze_record_v1.json")) else None), "note": "stage 1 of 3; stage 2 (Phase 08 values) and stage 3 (final execution lock) are separate and later", "git_head_at_build_(parent_commit_of_the_freeze_commit)": os.popen("git -C %s rev-parse HEAD" % ROOT).read().strip(),
            "environment": env_versions(), "frozen_decisions_sha256": __import__("validate_manifest").frozen_decisions_sha(), "pip_freeze_sha256": sha(os.popen("%s -m pip freeze 2>/dev/null" % sys.executable).read().encode()), "dataset": {k: _jl(os.path.join(ROOT, "data/splits/split_meta.json"))[k] for k in ("raw_sha256", "dev_csv_sha256", "manifest_sha256", "n_dev", "n_test", "ospi_canon_sha256", "make_split_sha256")},
            "files_sha256": {f: file_sha(f) for f in files}}
if __name__ == "__main__":
    rows = build(); out = os.path.join(ROOT, "phases", "07", "experiment_manifest.csv"); os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows -> phases/07/experiment_manifest.csv (sha256 {file_sha('phases/07/experiment_manifest.csv')[:16]}...)")
    if "--freeze" in sys.argv:
        json.dump(freeze_record("phases/07/experiment_manifest.csv"), open(os.path.join(ROOT, "phases", "07", "freeze_record.json"), "w"), indent=1); print("wrote phases/07/freeze_record.json")
