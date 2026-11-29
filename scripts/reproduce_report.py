#!/usr/bin/env python3
"""Regenerate the report's tables and figures from the saved results and compare them with the published ones.

  python scripts/reproduce_report.py

Steps: (1) check that the code, protocol and result files match the hashes recorded for the original
evaluation, (2) write 13 tables and 2 figures to outputs/report/, (3) compare them with results/published/.
This does not retrain any model and does not touch test data.
"""
import csv, hashlib, json, os, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tools")]
import report_assets
import validate_manifest

OUT = os.path.join(ROOT, "outputs", "report")
PUBLISHED = os.path.join(ROOT, "results", "published")


def path(*p):
    return os.path.join(ROOT, *p)


def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def load(p):
    with open(path(p)) as f:
        return json.load(f)


def provenance():
    """Checks against the records written by the original run."""
    lock = load("phases/09/final_lock.json")
    reveal = load("results/final_scores/REVEAL_RECORD.json")
    commit = load("results/final_predictions/COMMITMENT.json")
    split = load("data/splits/split_meta.json")
    body = {k: v for k, v in lock.items() if k not in ("lock_sha256", "final_test_authorized", "status")}
    frozen = [(f, h) for group in ("code", "configs", "docs", "freeze_records") for f, h in lock[group].items()]
    changed = [f for f, h in frozen if not os.path.exists(path(f)) or sha_file(path(f)) != h]
    yield "execution lock is unedited", sha_obj(body) == lock["lock_sha256"], lock["lock_sha256"][:16]
    yield f"{len(frozen)} frozen code, configuration and protocol files match the lock", not changed, changed
    yield ("prediction commitment is unedited and belongs to this lock",
           sha_obj({k: v for k, v in commit.items() if k != "commitment_sha256"}) == commit["commitment_sha256"]
           and commit["lock_sha256"] == lock["lock_sha256"], commit["commitment_sha256"][:16])
    results_ok = all(sha_file(path("results/final_scores", f)) == h for f, h in reveal["outputs_sha256"].items())
    yield ("held-out result files match the scoring record",
           results_ok and reveal["commitment_sha256"] == commit["commitment_sha256"], list(reveal["outputs_sha256"]))
    yield "split manifest matches the split record", sha_file(path("data/splits/split_manifest.csv")) == split["manifest_sha256"], ""
    yield ("frozen methodological decisions match the lock",
           validate_manifest.frozen_decisions_sha(63, 92) == lock["decisions_sha256_D0063_D0092"], "")


def data_lines(p):
    with open(p) as f:
        return [line.rstrip() for line in f if line.strip() and not line.startswith("%")]


def compare(outdir, published=PUBLISHED):
    """Yield (name, ok, detail) for each table and figure."""
    for name in sorted(os.listdir(os.path.join(published, "tables"))):
        new = os.path.join(outdir, "tables", name)
        ok = os.path.exists(new) and data_lines(new) == data_lines(os.path.join(published, "tables", name))
        yield f"table {name}", ok, "identical rows" if ok else "differs"

    def figure_points(p):
        with open(p, newline="") as f:
            return {(r["figure"], r["panel"], r["model"], r["condition"]):
                    (float(r["value"]), float(r["lo"]), float(r["hi"])) for r in csv.DictReader(f)}

    new, old = figure_points(os.path.join(outdir, "figure_values.csv")), figure_points(os.path.join(published, "figure_values.csv"))
    for figure in sorted({k[0] for k in old}):
        keys = [k for k in old if k[0] == figure]
        ok = all(k in new and max(abs(a - b) for a, b in zip(new[k], old[k])) <= 1e-12 for k in keys)
        ok = ok and sum(k[0] == figure for k in new) == len(keys)
        a, b = os.path.join(outdir, "figures", figure + ".pdf"), os.path.join(published, "figures", figure + ".pdf")
        same_bytes = os.path.exists(a) and sha_file(a) == sha_file(b)
        yield (f"{figure}: {len(keys)} plotted values and interval limits", ok,
               "PDF also byte-identical" if same_bytes else "PDF bytes differ (fonts or library build); compare visually")


def main():
    failed = 0

    def report(results):
        nonlocal failed
        for name, ok, detail in results:
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))

    print("1. Provenance")
    report(provenance())
    print("2. Generating tables and figures")
    shutil.rmtree(OUT, ignore_errors=True)
    done = report_assets.build(ROOT, OUT)
    print(f"      {done['tables']} tables, {done['numbers']} printed numbers, {done['points']} plotted points -> outputs/report/")
    print("3. Comparison with the published tables and figures")
    report(compare(OUT))
    print("\nALL CHECKS PASSED" if not failed else f"\n{failed} CHECK(S) FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
