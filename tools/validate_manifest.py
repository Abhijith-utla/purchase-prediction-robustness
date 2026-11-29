#!/usr/bin/env python3
"""Mechanical validation of the Phase 07 protocol freeze (no data is read except SHA-256 of registered files; nothing is trained).
Usage: python3 tools/validate_manifest.py [--profile full|nested_npv_only] [--ledger results/ledger/x.jsonl --require-tiers dev_mandatory,core ...] [--json out.json]
Checks: schema, unique ids, spec hashes, independent expected counts and condition sets, dependency graph, test-access isolation, configuration consistency, superseded decisions, freeze-record hashes.
With --ledger: completeness (every expected id DONE with a hash-verified artifact; MISSING / FAILED / UNEXPECTED / DUPLICATE reported); a non-zero exit means the gate fails."""
import argparse, csv, hashlib, itertools, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tools"))
COLS = ["exp_id", "kind", "tier", "stage", "executable_in", "test_access", "optional", "fallback_droppable", "model", "panel", "treatment", "condition_id", "features", "fold", "inner_fold", "config_idx", "seed", "depends_on", "artifact", "spec_sha256"]
def _jl(p):
    with open(p) as _f: return json.load(_f)
def sha(b): return hashlib.sha256(b).hexdigest()
def load_rows(path):
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh); hdr = rd.fieldnames; return hdr, list(rd)
def expected_conditions(P, panel):
    C = P["conditions"]; s = ["clean"] + [f"rand:{lv:.2f}:s{k:02d}" for lv in C["random_levels_nonzero"] for k in C["random_seed_indices"]] + [f"group:{g}" for g in C["group_outages"][panel]]; return s

def expected_rows(P):
    """Independent regeneration of every expected experiment from the protocol numbers (own loops; does not import or call the builder). Returns {exp_id: dict of identifying fields}."""
    D = P["design"]; C = P["conditions"]; X = {}; cfg = D["n_configs_per_learned_model"]; nf = D["folds"]; sd = D["model_seed"]
    with open(os.path.join(ROOT, P["references"]["corruption"])) as fh: cc = json.load(fh)
    def flags(i, pn):
        """Independent rules for tier/stage/optional/fallback_droppable/test_access/executable_in from the experiment id and the protocol."""
        pre = i.split(".")[0]; fin = pre == "FIN"; opt = pre == "SEED" or (pre == "DPILOT" and pn == "FULL")
        stage = {"SEL": "1_selection", "SELCFG": "1_selection", "THR": "1_selection", "FITF": "3a_final_refit", "FIN": "3b_final_batch"}.get(pre, "2_nested")
        if fin:
            tr, cond = i.split(".")[3], None; tier = None
        else: tier = "dev_optional" if opt else "dev_mandatory"
        return {"tier": tier, "stage": stage, "optional": "yes" if opt else "no", "fallback_droppable": "yes" if (pn == "FULL" and pre in ("NIN", "NOUT", "DPILOT")) else "no", "test_access": "yes" if fin else "no", "executable_in": "final_batch" if fin else "phase08"}
    def add(i, **kw): 
        if i in X: raise ValueError("generator collision " + i)
        d = {k: str(v) for k, v in kw.items()}; fl = flags(i, kw.get("panel", ""))
        if i.startswith("FIN."):
            base_core = kw["treatment"] == "base" and kw["panel"] == "NPV" and (kw["condition_id"] == "clean" or kw["condition_id"].startswith("rand:0.20:") or kw["condition_id"].startswith("group:"))
            fl["tier"] = "core" if base_core else ("secondary" if kw["treatment"] == "base" and not kw["condition_id"].startswith("subset:") else "appendix")
        d.update(fl); X[i] = d
    ncf = lambda m: 1 if m == "dummy" else cfg
    for pn in D["panels"]:
        for m in D["models"]:
            for c in range(ncf(m)):
                for f in range(nf): add(f"SEL.{pn}.{m}.base.c{c:02d}.f{f}", kind="fit_predict", panel=pn, model=m, treatment="base", condition_id="clean", fold=f, inner_fold="", config_idx=c, seed=sd, features="", depends_on="", artifact=f"results/dev/selection/SEL.{pn}.{m}.base.c{c:02d}.f{f}.npz")
            add(f"SELCFG.{pn}.{m}", kind="select_config", panel=pn, model=m, treatment="base", condition_id="clean", fold="", inner_fold="", config_idx="", seed="", features="", depends_on=";".join(f"SEL.{pn}.{m}.base.c{c:02d}.f{f}" for c in range(ncf(m)) for f in range(nf)), artifact=f"results/dev/selection/SELCFG.{pn}.{m}.json")
            add(f"THR.{pn}.{m}", kind="threshold", panel=pn, model=m, treatment="base", condition_id="clean", fold="", inner_fold="", config_idx="", seed="", features="", depends_on=f"SELCFG.{pn}.{m}", artifact=f"results/dev/thresholds/THR.{pn}.{m}.json")
            for o in range(nf):
                dep = []
                if m != "dummy":
                    for i in range(nf):
                        if i == o: continue
                        for c in range(cfg):
                            x = f"NIN.{pn}.{m}.o{o}.i{i}.c{c:02d}"; dep.append(x); add(x, kind="fit_predict", panel=pn, model=m, treatment="base", condition_id="clean", fold=o, inner_fold=i, config_idx=c, seed=sd, features="", depends_on="", artifact=f"results/dev/nested/{x}.npz")
                add(f"NOUT.{pn}.{m}.o{o}", kind="fit_predict", panel=pn, model=m, treatment="base", condition_id="clean", fold=o, inner_fold="", config_idx="", seed=sd, features="", depends_on=";".join(dep), artifact=f"results/dev/nested/NOUT.{pn}.{m}.o{o}.npz")
    add("ORIENT.NPV", kind="orientation", panel="NPV", model="", treatment="base", condition_id="clean", fold="", inner_fold="", config_idx="", seed="", features="", depends_on=";".join(f"NOUT.NPV.{m}.o{o}" for m in D["learned_models"] for o in range(nf)), artifact="results/dev/orientation_NPV.json")
    conds = lambda pn: ["clean"] + [f"rand:{lv:.2f}:s{k:02d}" for lv in C["random_levels_nonzero"] for k in C["random_seed_indices"]] + [f"group:{g}" for g in C["group_outages"][pn]]
    slug = lambda c: c.replace(":", "_")
    pil = lambda pn: [c for c in conds(pn) if c == "clean" or c.startswith("rand:0.20") or c.startswith("group:")]
    for pn in D["panels"]:
        for m in D["models"]:
            for o in range(nf):
                for c in pil(pn): x = f"DPILOT.{pn}.{m}.o{o}.{slug(c)}"; add(x, kind="predict_masked", panel=pn, model=m, treatment="base", condition_id=c, fold=o, inner_fold="", config_idx="", seed="", features="", depends_on=f"NOUT.{pn}.{m}.o{o}", artifact=f"results/dev/pilot/{x}.npz")
    add("PREC.NPV", kind="precision_analysis", panel="NPV", model="", treatment="base", condition_id="", fold="", inner_fold="", config_idx="", seed="", features="", depends_on=";".join(f"DPILOT.NPV.{m}.o{o}.{slug(c)}" for m in D["models"] if m in D["learned_models"] for o in range(nf) for c in pil("NPV")), artifact="results/dev/precision_NPV.json")
    for pn in D["panels"]:
        for m in ("rf", "xgb"):
            for sdd in range(1001, 1006):
                for o in range(nf): x = f"SEED.{pn}.{m}.s{sdd}.o{o}"; add(x, kind="fit_predict", panel=pn, model=m, treatment="base", condition_id="clean", fold=o, inner_fold="", config_idx="", seed=sdd, features="", depends_on=f"SELCFG.{pn}.{m}", artifact=f"results/dev/seed/{x}.npz")
    for tr, ms in D["treatment_models"].items():
        for pn in D["panels"]:
            for m in ms:
                add(f"FITF.{pn}.{m}.{tr}", kind="final_refit", panel=pn, model=m, treatment=tr, condition_id="", fold="", inner_fold="", config_idx="", seed=sd, features="", depends_on=f"SELCFG.{pn}.{m}", artifact=f"results/dev/final_models/FITF.{pn}.{m}.{tr}.joblib")
                for c in conds(pn): x = f"FIN.{pn}.{m}.{tr}.{slug(c)}"; add(x, kind="predict_masked", panel=pn, model=m, treatment=tr, condition_id=c, fold="", inner_fold="", config_idx="", seed=sd, features="", depends_on=f"FITF.{pn}.{m}.{tr}", artifact=f"results/final_predictions/{x}.npz")
                if tr == "base" and m in D["learned_models"]:
                    eligible = cc["panels"][pn]["eligible"]
                    for k in C["o1_sizes"][pn]:
                        for d, sub in enumerate(itertools.combinations(eligible, k)): x = f"FIN.{pn}.{m}.{tr}.subset_k{k}_d{d:02d}"; add(x, kind="predict_masked", panel=pn, model=m, treatment=tr, condition_id=f"subset:k{k}:d{d:02d}", fold="", inner_fold="", config_idx="", seed=sd, features="|".join(sub), depends_on=f"FITF.{pn}.{m}.{tr}", artifact=f"results/final_predictions/{x}.npz")
    return X
def validate(P, hdr, rows, profile="full", manifest_path=None):
    errs = []; E = lambda m: errs.append(m)
    if hdr != COLS: E(f"columns differ: {hdr}")
    ids = [r["exp_id"] for r in rows]
    if len(ids) != len(set(ids)): E("duplicate exp_id: " + str([i for i, c in __import__("collections").Counter(ids).items() if c > 1][:5]))
    key = lambda r: tuple(r[k] for k in ("kind", "panel", "model", "treatment", "condition_id", "fold", "inner_fold", "config_idx", "seed", "features"))
    ks = [key(r) for r in rows if r["kind"] != "select_config" and r["kind"] != "threshold" and r["kind"] not in ("orientation", "precision_analysis")]
    if len(ks) != len(set(ks)): E("two rows describe the same experiment under different ids")
    for r in rows:
        core = {k: v for k, v in r.items() if k != "spec_sha256"}
        if sha(json.dumps(core, sort_keys=True).encode()) != r["spec_sha256"]: E(f"spec hash mismatch {r['exp_id']}")
    # row-level equality with the independently regenerated expectation (catches mis-assigned, mislabelled, swapped or re-pathed rows)
    try: exp = expected_rows(P)
    except Exception as e: exp = {}; E(f"expected-row generator failed: {e}")
    got = {r["exp_id"]: r for r in rows}
    for i in sorted(set(exp) - set(got))[:10]: E(f"expected experiment missing from manifest: {i}")
    for i in sorted(set(got) - set(exp))[:10]: E(f"unexpected experiment in manifest: {i}")
    for i in sorted(set(exp) & set(got)):
        for k, v in exp[i].items():
            a, b = got[i][k], v
            if k == "depends_on": a, b = sorted(a.split(";")) if a else [], sorted(b.split(";")) if b else []      # dependency order is irrelevant
            if a != b: E(f"{i}: field {k} differs from the independent expectation ({str(a)[:60]} vs {str(b)[:60]})")
    arts = [r["artifact"] for r in rows]
    if len(arts) != len(set(arts)): E("artifact paths are not unique")
    idset = set(ids); sel = rows if profile == "full" else [r for r in rows if r["fallback_droppable"] != "yes"]
    for r in rows:
        for d in filter(None, r["depends_on"].split(";")):
            if d not in idset: E(f"{r['exp_id']} depends on unknown {d}")
    # acyclic by stage order
    stage_rank = {"1_selection": 1, "2_nested": 2, "3a_final_refit": 3, "3b_final_batch": 4}; byid = {r["exp_id"]: r for r in rows}
    for r in rows:
        for d in filter(None, r["depends_on"].split(";")):
            if d in byid and stage_rank[byid[d]["stage"]] > stage_rank[r["stage"]]: E(f"{r['exp_id']} depends on a later stage {d}")
    # test-access isolation
    for r in rows:
        fin = r["exp_id"].startswith("FIN.")
        if fin != (r["test_access"] == "yes"): E(f"test_access flag wrong: {r['exp_id']}")
        if fin and (r["executable_in"] != "final_batch" or r["stage"] != "3b_final_batch" or not r["artifact"].startswith("results/final_predictions/")): E(f"final row misplaced {r['exp_id']}")
        if not fin and r["executable_in"] != "phase08": E(f"dev row not executable in phase08: {r['exp_id']}")
        if not fin and any(byid[d]["exp_id"].startswith("FIN.") for d in filter(None, r["depends_on"].split(";")) if d in byid): E(f"dev row depends on final row {r['exp_id']}")
        if fin and not all(d.startswith("FITF.") for d in r["depends_on"].split(";")): E(f"final row must depend only on a final refit {r['exp_id']}")
    # independent expected counts
    X = P["expected_counts"]; cnt = lambda f: sum(1 for r in sel if f(r)); pre = lambda p: (lambda r: r["exp_id"].startswith(p))
    chk = lambda name, got, want: errs.append(f"count {name}: got {got}, expected {want}") if got != want else None
    chk("FIN total", cnt(pre("FIN.")), X["final_prediction_artifacts"]["total"])
    for t in ("core", "secondary", "appendix"): chk(f"FIN {t}", cnt(lambda r: r["exp_id"].startswith("FIN.") and r["tier"] == t), X["final_prediction_artifacts"][t])
    for tr in ("base", "s1", "s2"): chk(f"FITF {tr}", cnt(lambda r: r["exp_id"].startswith("FITF.") and r["treatment"] == tr), X["final_refits"][tr])
    chk("SEL", cnt(pre("SEL.")), X["selection_fits"]["total"]); chk("SELCFG", cnt(pre("SELCFG.")), X["selection_decisions"])
    chk("NIN", cnt(pre("NIN.")), X["nested_inner_fits"]["full_design" if profile == "full" else "npv_only_fallback"]); chk("NOUT", cnt(pre("NOUT.")), X["nested_outer_refits"]["full_design" if profile == "full" else "npv_only_fallback"])
    chk("DPILOT NPV", cnt(lambda r: r["exp_id"].startswith("DPILOT.NPV.")), X["dev_pilot_predictions"]["NPV_mandatory"]); chk("DPILOT FULL optional", cnt(lambda r: r["exp_id"].startswith("DPILOT.FULL.") and r["optional"] == "yes"), X["dev_pilot_predictions"]["FULL_optional"] if profile == "full" else 0)
    chk("THR", cnt(pre("THR.")), X["thresholds"]); chk("ORIENT", cnt(pre("ORIENT.")), X["orientation"]); chk("PREC", cnt(pre("PREC.")), X["precision_analysis"]); chk("SEED optional", cnt(pre("SEED.")), X["training_seed_diagnostic_optional"])
    if any(r["optional"] == "yes" and r["tier"] not in ("dev_optional",) for r in rows): E("optional flag outside dev_optional")
    if any(r["tier"] == "dev_optional" and r["optional"] != "yes" for r in rows): E("dev_optional row not flagged optional")
    # independent condition sets for the final batch
    D = P["design"]
    for tr, ms in D["treatment_models"].items():
        for pn in D["panels"]:
            for m in ms:
                got = {r["condition_id"] for r in rows if r["exp_id"].startswith(f"FIN.{pn}.{m}.{tr}.") and not r["condition_id"].startswith("subset:")}; want = set(expected_conditions(P, pn))
                if got != want: E(f"FIN condition set differs for {pn}/{m}/{tr}: missing {sorted(want - got)[:3]}, unexpected {sorted(got - want)[:3]}")
                sub = [r for r in rows if r["exp_id"].startswith(f"FIN.{pn}.{m}.{tr}.") and r["condition_id"].startswith("subset:")]
                if (tr == "base" and m in D["learned_models"]) != bool(sub): E(f"O1 presence wrong for {pn}/{m}/{tr}")
                if sub:
                    import ospi_corruption as K
                    want_n = sum(P["conditions"]["o1_counts"][pn].values())
                    if len(sub) != want_n: E(f"O1 count {pn}/{m}: {len(sub)} != {want_n}")
                    allsub = {"|".join(s) for k in P["conditions"]["o1_sizes"][pn] for s in K.all_subsets(pn, k)}
                    if {r["features"] for r in sub} != allsub: E(f"O1 subsets differ from full enumeration for {pn}/{m}")
    # dev pilot condition sets
    for pn in D["panels"]:
        for m in D["models"]:
            for o in range(D["folds"]):
                got = {r["condition_id"] for r in rows if r["exp_id"].startswith(f"DPILOT.{pn}.{m}.o{o}.")}; want = {c for c in expected_conditions(P, pn) if c == "clean" or c.startswith("rand:0.20") or c.startswith("group:")}
                if got != want: E(f"DPILOT conditions differ {pn}/{m}/o{o}")
    # nested structure: every NIN has 4 inner folds != outer; every learned NOUT depends on 12 x 4 NIN
    for r in rows:
        if r["exp_id"].startswith("NIN.") and r["inner_fold"] == r["fold"]: E(f"inner fold equals outer fold {r['exp_id']}")
        if r["exp_id"].startswith("NOUT.") and r["model"] != "dummy" and len(r["depends_on"].split(";")) != D["n_configs_per_learned_model"] * (D["folds"] - 1): E(f"NOUT dependency count {r['exp_id']}")
    return errs
def config_checks(P):
    errs = []; E = errs.append
    import ospi_pipeline as PL, ospi_corruption as K
    ss = _jl(os.path.join(ROOT, P["references"]["search_space"]))
    for m in P["design"]["models"]:
        if PL.search_space(m) != ss[m]: E(f"search space for {m} differs between code and config")
    cc = _jl(os.path.join(ROOT, P["references"]["corruption"])); st = _jl(os.path.join(ROOT, P["references"]["statistics"]))
    if sorted(cc["random_cell_masking"]["levels"]) != [0.0] + sorted(P["conditions"]["random_levels_nonzero"]): E("corruption levels differ from protocol")
    if cc["random_cell_masking"]["seed_indices"] != P["conditions"]["random_seed_indices"]: E("seed indices differ")
    if cc["group_outage_panels"]["pagevalues"] != ["FULL"] or cc["group_outages"].keys() != {"counts", "durations", "analytics_bounce_exit", "pagevalues"}: E("group outage definition differs")
    if cc["sensitivities"]["S2_median_mode_fill"]["models"] != ["lr", "rf", "xgb"] or cc["sensitivities"]["S1_native_nan"]["models"] != ["rf", "xgb"]: E("sensitivity models differ from protocol")
    for n, c in {"corruption": cc, "statistics": st}.items():
        if c["status"] != "FROZEN_PHASE07_PENDING_HUMAN_APPROVAL" and not str(c["status"]).startswith("FROZEN"): E(f"{n} config status is {c['status']}")
    m = st["margins_fixed"]
    if (m["delta_eq_pairwise_AP"], m["delta_D_differential_degradation"], m["delta_P_pagevalues_meaningful_effect"]) != (0.02, 0.02, 0.05): E("fixed margins differ from the approved values")
    if st["resampling"]["B"] != 5000 or st["resampling"]["bootstrap_validity"]["min_valid_fraction"] != 0.95: E("bootstrap settings differ")
    if st["threshold"].get("dummy_threshold_value") != 0.0 or st["threshold"].get("dummy_threshold_data_independent") is not True: E("Dummy threshold must be the predefined data-independent value 0.0")
    if st.get("complete_ordering_grid") != {"pairs": 3, "primary_conditions": 4}: E("complete_ordering grid must be 3 pairs x 4 primary conditions")
    if not {"H1", "H3c"} <= set(st["result_artifact_requirements"]): E("result artifact requirements missing")
    import csv as _c
    with open(os.path.join(ROOT, "registers/decisions.csv"), newline="") as fh: dec = {r["decision_id"]: r for r in _c.DictReader(fh)}
    for d in ("D-0070", "D-0075"):
        if not dec[d]["status"].startswith("SUPERSEDED"): E(f"{d} must be SUPERSEDED, is {dec[d]['status']}")
    for d, r in dec.items():
        if d[:2] == "D-" and d[2:].isdigit() and 63 <= int(d[2:]) <= 83 and not (r["status"].startswith("ACTIVE") or r["status"].startswith("SUPERSEDED")): E(f"{d} status {r['status']}")
    for f in (P["references"]["search_space"], P["references"]["corruption"], P["references"]["statistics"], "configs/protocol_v1.json"):
        if "PROVISIONAL" in open(os.path.join(ROOT, f)).read(): E(f"{f} still contains PROVISIONAL")
    import ospi_stats as S, inspect
    if S.dummy_threshold([0.1, 0.2]) != 0.0: E("dummy_threshold not data-independent")
    if "min_valid_abs" not in inspect.signature(S.h1_analysis).parameters: E("h1_analysis lacks bootstrap failure parameters")
    return errs
def frozen_decisions_sha(lo=63, hi=90):
    """Hash of the methodological content (id, phase, question, alternatives, choice, supersedes) of decisions D-lo..D-hi. Status/evidence columns and later rows are bookkeeping and excluded, so recording approvals or appending registers does not invalidate the freeze."""
    import csv as _c, re
    with open(os.path.join(ROOT, "registers/decisions.csv"), newline="") as fh: rows = list(_c.DictReader(fh))
    sel = [[r[k] for k in ("decision_id", "phase", "question", "alternatives", "choice", "supersedes")] for r in rows if re.fullmatch(r"D-\d{4}", r["decision_id"]) and lo <= int(r["decision_id"][2:]) <= hi]
    return hashlib.sha256(json.dumps(sel).encode()).hexdigest()
def freeze_checks(rec_path):
    errs = []; E = errs.append
    if not os.path.exists(rec_path): return ["freeze_record.json missing"]
    rec = _jl(rec_path); bad = [f for f, h in rec["files_sha256"].items() if not os.path.exists(os.path.join(ROOT, f)) or sha(open(os.path.join(ROOT, f), "rb").read()) != h]
    if bad: E(f"files changed since the freeze record: {bad}")
    import numpy, pandas, scipy, sklearn, xgboost
    import platform
    if rec["environment"]["python"] != platform.python_version(): E(f"python {rec['environment']['python']} != {platform.python_version()}")
    cur = {"numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__}
    for k, v in cur.items():
        if rec["environment"][k] != v: E(f"environment {k}: record {rec['environment'][k]} != current {v}")
    import subprocess
    pf = hashlib.sha256(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.encode()).hexdigest()
    if rec.get("pip_freeze_sha256") != pf: E("pip freeze fingerprint differs from the freeze record (environment changed)")
    fd = frozen_decisions_sha()
    if rec.get("frozen_decisions_sha256") != fd: E("frozen methodological decision rows changed")
    dev = os.path.join(ROOT, "data/development/dev.csv")
    if os.path.exists(dev) and sha(open(dev, "rb").read()) != rec["dataset"]["dev_csv_sha256"]: E("dev.csv hash differs from the split record")
    return errs
def completeness(rows, ledger_path, tiers, profile="full"):
    """Each required experiment must have exactly ONE authoritative verified result (runner.authoritative: latest entry DONE, artifact exists, sha256 matches; earlier different-key entries are historical recomputation;
    same-key/different-hash is a CONFLICT). Also: every authoritative result's recorded upstream hashes must equal the current authoritative hashes of its dependencies (a stale downstream result is reported)."""
    import ospi_runner as R
    byid = {r["exp_id"]: r for r in rows}; want = {i: r for i, r in byid.items() if r["tier"] in tiers and r["optional"] != "yes" and (profile == "full" or r["fallback_droppable"] != "yes")}
    auth, problems, n_hist = R.authoritative(ledger_path, lambda i: os.path.join(ROOT, byid[i]["artifact"]) if i in byid else "/nonexistent")
    errs = []; unexpected = {i for i in R.read_ledger(ledger_path) if i not in byid}
    errs += [f"UNEXPECTED ledger id {i}" for i in sorted(unexpected)]
    for pr in problems:
        pid = pr.split()[-1]
        if pid in want or pr.startswith("CONFLICT") and pid in want: errs.append(pr)
    for i in sorted(want):
        if i not in auth and not any(pr.endswith(" " + i) for pr in problems): errs.append(f"MISSING {i}")
    for i, e in auth.items():
        if i not in want: continue
        rec = e.get("upstream_artifact_sha256"); rec = {} if rec in (None, "none") else rec
        if not isinstance(rec, dict) or e.get("upstream_artifact_sha256") is None: errs.append(f"STALE {i}: no upstream fingerprint recorded"); continue
        deps = set(filter(None, byid[i]["depends_on"].split(";")))
        if set(rec) != deps: errs.append(f"STALE {i}: recorded upstream set differs from the manifest dependencies"); continue
        for d, h in rec.items():
            if d in auth and auth[d]["artifact_sha256"] != h: errs.append(f"STALE {i}: built from an older {d}")
            elif d not in auth and d in want: errs.append(f"STALE {i}: dependency {d} has no authoritative result")
    return errs
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--profile", default="full", choices=["full", "nested_npv_only"]); ap.add_argument("--manifest", default=os.path.join(ROOT, "phases/07/experiment_manifest.csv"))
    ap.add_argument("--ledger"); ap.add_argument("--require-tiers", default="dev_mandatory"); ap.add_argument("--no-freeze-record", action="store_true"); ap.add_argument("--json"); a = ap.parse_args()
    P = _jl(os.path.join(ROOT, "configs/protocol_v1.json")); hdr, rows = load_rows(a.manifest)
    res = {"manifest_rows": len(rows), "structure": validate(P, hdr, rows, a.profile), "configuration": config_checks(P)}
    if not a.no_freeze_record: res["freeze_record"] = freeze_checks(os.path.join(ROOT, "phases/07/freeze_record.json"))
    if a.ledger: res["completeness"] = completeness(rows, a.ledger, a.require_tiers.split(","), a.profile)
    n = sum(len(v) for v in res.values() if isinstance(v, list)); res["n_errors"] = n; res["profile"] = a.profile
    if a.json: json.dump(res, open(a.json, "w"), indent=1)
    for k, v in res.items():
        if isinstance(v, list): print(f"{k}: {'PASS' if not v else 'FAIL'}"); [print("   ", e) for e in v[:20]]
    print(f"manifest rows {len(rows)}; errors {n}"); sys.exit(1 if n else 0)
