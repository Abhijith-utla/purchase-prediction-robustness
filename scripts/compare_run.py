#!/usr/bin/env python3
"""Compare a completed full run (scripts/replicate.py) with the records of the original evaluation.

  python scripts/compare_run.py                  # reads replication/
  python scripts/compare_run.py --workdir DIR

Prints one line per item and writes DIR/comparison.json. EXACT means identical hashes or values;
DIFF lines give the largest absolute difference where the values are numbers. The exit status is 1
if anything differs. This only reads files: it does not train or score anything.
"""
import argparse, csv, hashlib, json, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tools")]
import public_split
import reproduce_report


def sha_file(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load(path):
    with open(path) as f:
        return json.load(f)


def compare_json(old, new, skip=("runtime_s",)):
    """Return (numbers compared, largest absolute difference, paths of all other differences)."""
    count, worst, other = 0, 0.0, []

    def walk(a, b, where):
        nonlocal count, worst
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in skip:
                    walk(a.get(k), b.get(k), f"{where}/{k}")
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{where}/{i}")
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)):
            count += 1
            if math.isnan(a) or math.isnan(b):
                if not (math.isnan(a) and math.isnan(b)):
                    other.append(where)
            elif a != b:
                worst = max(worst, abs(a - b))
        elif type(a) is not type(b) or a != b:
            other.append(where)

    walk(old, new, "")
    return count, worst, other


def hash_map(expected, actual):
    """Compare two {name: sha256} maps."""
    names = sorted(set(expected) | set(actual))
    differing = [n for n in names if expected.get(n) is None or expected.get(n) != actual.get(n)]
    return len(names) - len(differing), len(names), differing


def compare(workdir):
    """Yield one dict per item: name, exact, detail."""
    repo = os.path.join(workdir, "repo")
    old = lambda *p: os.path.join(ROOT, *p)
    new = lambda *p: os.path.join(repo, *p)

    def item(name, exact, detail, **extra):
        return {"name": name, "exact": bool(exact), "detail": detail, **extra}

    def hashes(name, expected, actual, count=None):
        same, total, differing = hash_map(expected, actual)
        ok = not differing and (count is None or total == count)
        return item(name, ok, f"{same}/{total} identical" + (f"; first differing: {differing[:3]}" if differing else ""),
                    identical=same, total=total)

    def values(name, a, b):
        n, worst, other = compare_json(a, b)
        detail = f"{n} numbers, largest absolute difference {worst:.3g}, {len(other)} other differences"
        return item(name, worst == 0 and not other, detail + (f" (first: {other[:3]})" if other else ""),
                    numbers=n, max_abs_difference=worst, other_differences=len(other))

    # 1. split
    meta = load(old("data/splits/split_meta.json"))
    place = {"dev.csv": new("data/development/dev.csv"), "split_manifest.csv": new("data/splits/split_manifest.csv"),
             "test_features.csv": os.path.join(workdir, "holdout/test_features.csv"),
             "test_labels.csv": os.path.join(workdir, "holdout/test_labels.csv")}
    yield hashes("data split files", {n: meta[k] for n, k in public_split.RECORDED_KEYS.items()},
                 {n: sha_file(p) for n, p in place.items()}, 4)

    # 2. development
    lock_old, lock_new = load(old("phases/09/final_lock.json")), load(new("phases/09/final_lock.json"))
    ledger_path = old("results/published/dev_ledger.jsonl")
    yield item("original development ledger matches the original lock",
               sha_file(ledger_path) == lock_old["phase08"]["ledger_sha256"], "reference check")
    with open(ledger_path) as f:
        original = {e["exp_id"]: e["artifact_sha256"] for e in map(json.loads, f)}
    with open(old("phases/07/experiment_manifest.csv"), newline="") as f:
        artifact = {r["exp_id"]: r["artifact"] for r in csv.DictReader(f)}
    yield hashes("development experiment outputs", original, {i: sha_file(new(artifact[i])) for i in original}, 2166)
    with open(old("results/published/dev_nested_outer_ap.csv"), newline="") as f:
        published = {r["exp_id"]: float(r["outer_ap"]) for r in csv.DictReader(f)}
    import numpy as np
    fresh = {}
    for i in published:
        if os.path.exists(new(artifact[i])):
            with np.load(new(artifact[i])) as z:
                fresh[i] = float(z["outer_ap"])
    yield values("development outer-fold average precision", published, fresh)
    pick = lambda lock: {k: {x: v[x] for x in ("config", "params", "mean_fold_ap")} for k, v in lock["selected"].items()}
    yield values("selected hyperparameters (8 model/panel pairs)", pick(lock_old), pick(lock_new))
    cut = lambda lock: {k: v["threshold"] for k, v in lock["thresholds"].items()}
    yield values("classification thresholds (8)", cut(lock_old), cut(lock_new))
    yield hashes("fitted pipelines", {k: v["sha256"] for k, v in lock_old["fitted_pipelines"].items()},
                 {k: v["sha256"] for k, v in lock_new["fitted_pipelines"].items()}, 18)
    yield values("model orientation and analysis settings",
                 {"pairs": lock_old["orientation"]["pairs"], "analysis": lock_old["analysis"]},
                 {"pairs": lock_new["orientation"]["pairs"], "analysis": lock_new["analysis"]})

    # 3. test inputs and predictions
    commit_old = load(old("results/final_predictions/COMMITMENT.json"))
    commit_new = load(new("results/final_predictions/COMMITMENT.json"))
    yield hashes("missingness masks", commit_old["mask_files"], commit_new["mask_files"], 300)
    yield hashes("mask fingerprints", commit_old["mask_fingerprints"], commit_new["mask_fingerprints"], 300)
    yield hashes("prediction files", commit_old["predictions"], commit_new["predictions"], 1440)

    # 4. held-out results
    res_old = load(old("results/final_scores/final_results.json"))
    res_new = load(new("results/final_scores/final_results.json"))
    yield values("held-out metrics and intervals", res_old, res_new)
    decisions = lambda r: {"H1": [r["H1"]["verdict"], r["H1"]["cells"]], "H2": r["H2"]["outcome"],
                           **{h + " cells": {c: v["class"] for c, v in r[h]["cells"].items()}
                              for h in ("H2", "H3a", "H3b", "H3c")}}
    same = decisions(res_old) == decisions(res_new)
    yield item("hypothesis decisions", same,
               f"H1 {res_new['H1']['verdict']}, H2 {res_new['H2']['outcome']}; all cell classes "
               + ("identical" if same else "NOT identical"))
    yield hashes("held-out results report", {"final_results_tables.md": load(old("results/final_scores/REVEAL_RECORD.json"))
                 ["outputs_sha256"]["final_results_tables.md"]},
                 {"final_results_tables.md": sha_file(new("results/final_scores/final_results_tables.md"))}, 1)
    yield values("error analysis", load(old("results/phase13/error_analysis.json")), load(new("results/phase13/error_analysis.json")))

    # 5. tables and figures
    out = os.path.join(workdir, "outputs")
    checks = list(reproduce_report.compare(out))
    tables = [c for c in checks if c[0].startswith("table ")]
    yield item("report tables", len(tables) == 13 and all(c[1] for c in tables),
               f"{sum(c[1] for c in tables)}/{len(tables)} with identical rows")

    def points(path):
        with open(path, newline="") as f:
            return {"|".join((r["figure"], r["panel"], r["model"], r["condition"])):
                    [float(r["value"]), float(r["lo"]), float(r["hi"])] for r in csv.DictReader(f)}

    yield values("figure values and interval limits", points(old("results/published/figure_values.csv")),
                 points(os.path.join(out, "figure_values.csv")))
    published_figs = old("results/published/figures")
    yield hashes("figure PDF files", {n: sha_file(os.path.join(published_figs, n)) for n in sorted(os.listdir(published_figs))
                 if n.endswith(".pdf")},
                 {n: sha_file(os.path.join(out, "figures", n)) for n in sorted(os.listdir(published_figs))
                 if n.endswith(".pdf")}, 2)


def run(workdir):
    """Print the comparison, write comparison.json and return the number of differing items."""
    results = []
    for r in compare(workdir):
        results.append(r)
        print(f"   {'EXACT' if r['exact'] else 'DIFF '}  {r['name']}: {r['detail']}", flush=True)
    differing = sum(not r["exact"] for r in results)
    with open(os.path.join(workdir, "comparison.json"), "w") as f:
        json.dump({"items_compared": len(results), "items_differing": differing, "items": results}, f, indent=1)
    print(f"   {len(results) - differing} of {len(results)} comparisons exact; details in comparison.json")
    return differing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=os.path.join(ROOT, "replication"))
    a = ap.parse_args()
    workdir = os.path.abspath(a.workdir)
    if not os.path.exists(os.path.join(workdir, "done", "report")):
        sys.exit(f"FAIL: no completed run in {workdir}; run  python scripts/replicate.py  first")
    if load(os.path.join(workdir, "mode.json"))["synthetic"]:
        sys.exit("FAIL: that run used synthetic data; there is nothing to compare")
    sys.exit(1 if run(workdir) else 0)


if __name__ == "__main__":
    main()
