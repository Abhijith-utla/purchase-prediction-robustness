#!/usr/bin/env python3
"""Phase 08 manifest-driven, resumable development runner (development data only; never touches data/protected or the vault).
Usage: python3 tools/run_logged.py <name> -- python3 tools/run_phase08.py --stage {pilot,sel,selcfg,nested,final,dpilot,prec,all} [--workers 6] [--profile full|nested_npv_only] [--optional] [--limit-configs K (tests only)]
Every task = one manifest row; cache keys include code, dataset/split hashes, library versions, train id-set hash and the sha256 of every dependency artifact; results go to an append-only ledger (results/ledger/phase08.jsonl).
Synthetic mode (tests): OSPI_DEV_DIR (dev.csv + split_manifest.csv) and OSPI_OUT_ROOT redirect inputs/outputs."""
import argparse, csv, hashlib, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[k] = "1"
import numpy as np, pandas as pd
import ospi_dev as D, ospi_runner as R
MANIFEST = os.path.join(ROOT, "phases/07/experiment_manifest.csv")
def sha_files(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f: h.update(f.read())
    return h.hexdigest()
def load_manifest(path=MANIFEST):
    with open(path, newline="") as f: rows = list(csv.DictReader(f))
    return rows
def prefix(r): return r["exp_id"].split(".")[0]
def stage_rows(rows, stage, profile, optional, k):
    keep = lambda r: (profile == "full" or r["fallback_droppable"] != "yes") and (optional or r["optional"] != "yes") and (k is None or r["config_idx"] in ("", None) or int(r["config_idx"]) < k)
    R_ = [r for r in rows if keep(r)]; pr = lambda r: prefix(r); P = lambda r: r["panel"]
    sel_ = lambda *pre: [r for r in R_ if pr(r) in pre]
    if stage == "pilot": return [r for r in sel_("SEL") if P(r) == "NPV" and r["fold"] == "0"]
    if stage == "sel": return sorted(sel_("SEL"), key=lambda r: (P(r) != "NPV",))
    if stage == "selcfg": return sel_("SELCFG") + sel_("THR")
    if stage == "nested": return sorted(sel_("NIN", "NOUT", "ORIENT"), key=lambda r: (P(r) != "NPV", {"NIN": 0, "NOUT": 1, "ORIENT": 2}[pr(r)]))
    if stage == "final": return sel_("FITF")
    if stage == "dpilot": return sel_("DPILOT")
    if stage == "prec": return sel_("PREC")
    if stage == "seed": return sel_("SEED")
    raise ValueError(stage)
def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--profile", default="full"); ap.add_argument("--optional", action="store_true")
    ap.add_argument("--limit-configs", type=int); ap.add_argument("--manifest", default=MANIFEST); ap.add_argument("--B", type=int, default=5000); ap.add_argument("--ledger"); a = ap.parse_args(argv)
    allrows = load_manifest(a.manifest); man = {r["exp_id"]: r for r in allrows}; ledger = a.ledger or os.path.join(D.out_root(), "results/ledger/phase08.jsonl")
    stages = ["sel", "selcfg", "nested", "final", "dpilot", "prec"] if a.stage == "all" else [a.stage]
    real = os.environ.get("OSPI_DEV_DIR") is None; X, y, fold, grp = D.data()
    if real: meta = D.load_json(os.path.join(ROOT, "data/splits/split_meta.json")); ds = {"dev_csv": meta["dev_csv_sha256"], "manifest": meta["manifest_sha256"]}
    else: ds = {"dev_csv": D.sha_file(os.path.join(D.dev_dir(), "dev.csv")), "manifest": D.sha_file(os.path.join(D.dev_dir(), "split_manifest.csv"))}
    import sklearn, xgboost, scipy
    code = sha_files([os.path.join(ROOT, "src", f) for f in ("ospi_dev.py", "ospi_pipeline.py", "ospi_stats.py", "ospi_corruption.py", "ospi_runner.py")]); env = {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "scipy": scipy.__version__}
    cfg_sha = sha_files([os.path.join(ROOT, "configs", f) for f in ("phase04_search_space.json", "phase05_corruption.json", "phase06_statistics.json", "protocol_v1.json")])
    def train_sha(r):
        ids = D.train_ids_for(r, fold); return "n/a:" + r["kind"] if ids is None else hashlib.sha256(np.sort(ids).astype(np.int64).tobytes()).hexdigest()
    summary = {}
    for st in stages:
        rows = stage_rows(allrows, st, a.profile, a.optional, a.limit_configs); ids = {r["exp_id"] for r in rows}; led = R.read_ledger(ledger)
        tasks = []
        for r in rows:
            deps = [d for d in r["depends_on"].split(";") if d]
            if prefix(r) in ("SELCFG", "NOUT", "PREC") and r["depends_on"]:      # failed/missing fits are excluded from selection, never imputed; completeness will still flag them
                deps = [d for d in deps if (d in ids and d not in led) or (led.get(d, {}).get("status") == "DONE")]
                if a.limit_configs is not None: deps = [d for d in deps if d in man and (man[d]["config_idx"] in ("", None) or int(man[d]["config_idx"]) < a.limit_configs)]
            tasks.append({"exp_id": r["exp_id"], "spec_sha256": r["spec_sha256"], "depends_on": deps, "row": r, "manifest": man, "n_configs": a.limit_configs or 12, "B": a.B})
        comp = lambda t: {"code": code, "config": cfg_sha, "dataset": json.dumps(ds, sort_keys=True), "env": json.dumps(env, sort_keys=True), "train_rowid_sha256": train_sha(t["row"]), "n_configs": str(t["n_configs"]) if prefix(t["row"]) in ("SELCFG", "NOUT") else "n/a", "B": str(t["B"]) if prefix(t["row"]) == "PREC" else "n/a"}
        t0 = time.time(); status = R.run_tasks(tasks, D.run, ledger, comp, lambda t: D.art(t["row"]), workers=a.workers, artifact_of_id=lambda i: D.art(man[i]))
        cnt = {}
        for v in status.values(): cnt[v] = cnt.get(v, 0) + 1
        summary[st] = {"tasks": len(tasks), "status": cnt, "wall_s": round(time.time() - t0, 1)}; print(st, summary[st], flush=True)
        if cnt.get("FAILED") or cnt.get("BLOCKED"): print("STOP: failures/blocked tasks in stage", st, "(see ledger); mandatory failures need a human decision", flush=True); break
    os.makedirs(os.path.join(D.out_root(), "results/phase08"), exist_ok=True)
    with open(os.path.join(D.out_root(), "results/phase08", f"stage_{a.stage}_{int(time.time())}.json"), "w") as f: json.dump(summary, f, indent=1)
    return summary
if __name__ == "__main__": s = main(); sys.exit(0 if all(not v["status"].get("FAILED") and not v["status"].get("BLOCKED") for v in s.values()) else 2)
