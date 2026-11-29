#!/usr/bin/env python3
"""Run every test file. All tests use synthetic data. Takes four to six minutes.

  python scripts/run_tests.py

One test compares the installed packages with the record of the original machine. It is expected
to fail anywhere else, and is reported as such.
"""
import glob, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVIRONMENT_TEST = "test_environment_and_decision_fingerprints_are_checked"


def main():
    total = expected = 0
    broken = []
    for path in sorted(glob.glob(os.path.join(ROOT, "tests", "test_*.py"))):
        name = os.path.basename(path)
        start = time.time()
        run = subprocess.run([sys.executable, path], cwd=ROOT, capture_output=True, text=True,
                             env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        out = run.stdout + run.stderr
        count = sum(int(n) for n in re.findall(r"^Ran (\d+) tests?", out, re.M))
        total += count
        failing = re.findall(r"^(?:FAIL|ERROR): (\w+)", out, re.M)
        if run.returncode == 0:
            status = "PASS"
        elif failing == [ENVIRONMENT_TEST]:
            status = "PASS except the environment record check (expected off the original machine)"
            expected += 1
        else:
            status = "FAIL " + ", ".join(failing)
            broken.append((name, out[-3000:]))
        print(f"{name:34s} {count:3d} tests  {time.time() - start:5.0f} s  {status}", flush=True)
    for name, tail in broken:
        print(f"\n----- {name} -----\n{tail}")
    print(f"\n{total} tests run, {expected} expected environment failure(s), {len(broken)} file(s) with unexpected failures")
    sys.exit(1 if broken or not total else 0)


if __name__ == "__main__":
    main()
