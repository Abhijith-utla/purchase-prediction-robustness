#!/usr/bin/env python3
"""Run the whole experiment again from the public dataset (an independent replication).

  python scripts/get_data.py
  python scripts/replicate.py --workers 6

Everything is written under replication/, which is a separate copy of the code. The recorded
results in this repository are never overwritten. Completed steps are skipped on a rerun.
The original tools in tools/ are run unchanged, in the original order: split, development,
protocol freeze, lock, predictions, commit, scoring, analysis. The person running this acts as
their own test custodian; the held-out labels are used only by the scoring step.

  --stop-after develop     run model selection and refits only; no test predictions or scoring
  --synthetic FILE         smoke-test the pipeline on made-up data with the same columns
"""
import argparse, json, os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tools")]
import get_data
import public_split

STEPS = ["split", "develop", "validate", "freeze", "lock", "authorize", "predict", "commit", "score", "analyse", "report"]
CODE_DIRS = ["src", "tools", "tests", "configs", "registers", "phases"]
ORIGINAL_ONLY = {"final_lock.json", "final_prediction_manifest.csv"}    # a replication builds its own


class Run:
    def __init__(self, a):
        self.a = a
        self.work = os.path.abspath(a.workdir)
        self.repo = os.path.join(self.work, "repo")
        self.holdout = os.path.join(self.work, "holdout")
        self.done_dir = os.path.join(self.work, "done")

    def p(self, *x):
        return os.path.join(self.repo, *x)

    def call(self, *args):
        print("   $ python " + " ".join(args), flush=True)
        if subprocess.run([sys.executable, *args], cwd=self.repo).returncode:
            sys.exit(f"FAIL: {args[0]} stopped; see the message above")

    def git(self, *args):
        subprocess.run(["git", "-C", self.repo, "-c", "user.name=replication", "-c", "user.email=replication@localhost",
                        "-c", "commit.gpgsign=false", *args], check=True, stdout=subprocess.DEVNULL)

    def prepare(self):
        mode = {"synthetic": bool(self.a.synthetic)}
        record = os.path.join(self.work, "mode.json")
        if os.path.exists(record):
            if json.load(open(record)) != mode:
                sys.exit(f"FAIL: {self.work} holds a run with different settings; choose another --workdir")
            return
        if os.path.exists(self.work) and os.listdir(self.work):
            sys.exit(f"FAIL: {self.work} exists and is not a replication directory")
        skip = lambda d, names: [n for n in names if n == "__pycache__" or n in ORIGINAL_ONLY]
        for d in CODE_DIRS:
            shutil.copytree(os.path.join(ROOT, d), self.p(d), ignore=skip)
        for d in ("data/splits", "data/development", "data/protected", "results/ledger", "phases/13"):
            os.makedirs(self.p(d), exist_ok=True)
        with open(self.p(".gitignore"), "w") as f:
            f.write("__pycache__/\ndata/development/\ndata/protected/\n")
        os.makedirs(self.done_dir, exist_ok=True)
        os.makedirs(self.holdout, exist_ok=True)
        subprocess.run(["git", "init", "-q", self.repo], check=True)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "replication workspace")
        json.dump(mode, open(record, "w"))

    def split(self):
        source = self.a.synthetic or get_data.DEST
        if not os.path.exists(source):
            sys.exit("FAIL: dataset not found; run  python scripts/get_data.py  first")
        raw = open(source, "rb").read()
        recorded = json.load(open(os.path.join(ROOT, "data/splits/split_meta.json")))
        import hashlib
        raw_sha = hashlib.sha256(raw).hexdigest()
        if self.a.synthetic:
            if raw_sha == recorded["raw_sha256"]:
                sys.exit("FAIL: --synthetic must not be given the real dataset")
        else:
            try:
                get_data.validate(raw, recorded["raw_sha256"])
            except ValueError as e:
                sys.exit(f"FAIL: {e}")
        files, info = public_split.split(raw)
        for name, ok in info["checks"].items():
            print(f"   {'PASS' if ok else 'FAIL'}  {name}")
        if not all(info["checks"].values()):
            sys.exit("FAIL: split checks")
        if not self.a.synthetic:
            wrong = [n for n, k in public_split.RECORDED_KEYS.items() if info["sha256"][n] != recorded[k]]
            if wrong:
                sys.exit(f"FAIL: rebuilt files differ from the recorded hashes: {wrong} (check package versions)")
            print("   PASS  all four split files are byte-identical to the original split")
        where = {"dev.csv": self.p("data/development"), "split_manifest.csv": self.p("data/splits"),
                 "test_features.csv": self.holdout, "test_labels.csv": self.holdout}
        for name, data in files.items():
            with open(os.path.join(where[name], name), "wb") as f:
                f.write(data)
        if self.a.synthetic:
            meta = {"raw_sha256": raw_sha, "split_seed": 42, "cv_seed": 42,
                    "ospi_canon_sha256": get_sha(self.p("tools/ospi_canon.py")),
                    "make_split_sha256": get_sha(self.p("tools/make_split.py")),
                    **{k: info[k] for k in ("n_rows", "n_dev", "n_test", "n_groups", "n_dev_positive")},
                    **{k: info["sha256"][n] for n, k in public_split.RECORDED_KEYS.items()}}
            json.dump(meta, open(self.p("data/splits/split_meta.json"), "w"), indent=1)
        else:
            shutil.copyfile(os.path.join(ROOT, "data/splits/split_meta.json"), self.p("data/splits/split_meta.json"))
        print(f"   development {info['n_dev']} sessions, test {info['n_test']} sessions")

    def develop(self):
        self.call("tools/run_phase08.py", "--stage", "all", "--workers", str(self.a.workers))

    def validate(self):
        self.call("tools/validate_manifest.py", "--no-freeze-record", "--ledger", "results/ledger/phase08.jsonl",
                  "--require-tiers", "dev_mandatory")

    def freeze(self):
        self.call("tools/build_manifest.py", "--freeze")

    def lock(self):
        self.call("tools/build_final_lock.py")

    def authorize(self):
        sha = json.load(open(self.p("phases/09/final_lock.json")))["lock_sha256"]
        self.call("tools/authorize_final.py", "--lock-sha", sha, "--i-am-the-test-custodian")

    def predict(self):
        shutil.copyfile(os.path.join(self.holdout, "test_features.csv"), self.p("data/protected/test_features.csv"))
        self.call("tools/run_final_predictions.py")

    def commit(self):
        self.git("add", "results/final_predictions", "results/ledger/final_predictions.jsonl")
        self.git("commit", "-q", "-m", "predictions committed before scoring")

    def score(self):
        sha = json.load(open(self.p("results/final_predictions/COMMITMENT.json")))["commitment_sha256"]
        self.call("tools/score_final.py", "--labels", os.path.join(self.holdout, "test_labels.csv"), "--commitment-sha", sha)

    def analyse(self):
        self.call("tools/phase13_error_analysis.py")

    def report(self):
        import report_assets, reproduce_report
        out = os.path.join(self.work, "outputs")
        shutil.rmtree(out, ignore_errors=True)
        report_assets.build(self.repo, out)
        print(f"   tables and figures written to {os.path.relpath(out, ROOT)}/")
        if self.a.synthetic:
            print("   synthetic data: no comparison with the published results")
            return
        new = json.load(open(self.p("results/final_scores/final_results.json")))
        old = json.load(open(os.path.join(ROOT, "results/final_scores/final_results.json")))
        count, worst, other = compare_json(old, new)
        print(f"   held-out results: {count} numbers compared, largest absolute difference {worst:.3g}, "
              f"{len(other)} non-numeric differences" + (f" (first: {other[:3]})" if other else ""))
        for name, ok, detail in reproduce_report.compare(out):
            print(f"   {'SAME ' if ok else 'DIFF '} {name}")


def get_sha(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def compare_json(old, new, skip=("runtime_s",)):
    """Return (numbers compared, largest absolute difference, other differences)."""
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
            worst = max(worst, abs(a - b))
        elif a != b:
            other.append(where)

    walk(old, new, "")
    return count, worst, other


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument("--workdir", default=os.path.join(ROOT, "replication"))
    ap.add_argument("--stop-after", choices=STEPS)
    ap.add_argument("--synthetic")
    a = ap.parse_args()
    if a.synthetic:
        a.synthetic = os.path.abspath(a.synthetic)
    run = Run(a)
    run.prepare()
    for number, step in enumerate(STEPS, 1):
        marker = os.path.join(run.done_dir, step)
        if os.path.exists(marker):
            print(f"[{number}/{len(STEPS)}] {step}: already done")
        else:
            print(f"[{number}/{len(STEPS)}] {step}", flush=True)
            start = time.time()
            getattr(run, step)()
            open(marker, "w").close()
            print(f"   done in {time.time() - start:.0f} s", flush=True)
        if step == a.stop_after:
            print(f"stopped after {step}")
            return
    print("REPLICATION COMPLETE: results in", os.path.relpath(run.work, ROOT))


if __name__ == "__main__":
    main()
