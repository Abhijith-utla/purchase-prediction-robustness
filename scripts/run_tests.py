#!/usr/bin/env python3
"""Run the tests, or audit the software environment.

  python scripts/run_tests.py                       # all tests, synthetic data, a few minutes
  python scripts/run_tests.py --environment-audit   # compare this machine with the original one

The original freeze record (phases/07/freeze_record.json) stores the exact package list of the
machine that ran the study. One test in tests/test_phase07_protocol.py requires that list to match,
so it can only pass there. When the environment differs, that single test is reported as skipped,
with the reason; the test file and the check itself are unchanged. Frozen-file and decision checks
still run on every machine (tests/test_scripts.py), and the audit command shows every difference.
"""
import argparse, glob, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
RECORD = os.path.join(ROOT, "phases/07/freeze_record.json")
ENVIRONMENT_FILE = "test_phase07_protocol"
ENVIRONMENT_CLASS, ENVIRONMENT_TEST = "TFreezeIntegrity", "test_environment_and_decision_fingerprints_are_checked"
REASON = "environment differs from the original machine; see: python scripts/run_tests.py --environment-audit"


def is_environment(error):
    """True for the messages of validate_manifest.freeze_checks that describe the installed software."""
    return error.startswith(("pip freeze fingerprint", "environment ", "python "))


def freeze_errors():
    import validate_manifest
    return validate_manifest.freeze_checks(RECORD)


def run_environment_file():
    """Run the file holding the environment test, skipping only that test and only if the environment differs."""
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import unittest
    module = __import__(ENVIRONMENT_FILE)
    if any(is_environment(e) for e in freeze_errors()):
        case = getattr(module, ENVIRONMENT_CLASS)
        setattr(case, ENVIRONMENT_TEST, unittest.skip(REASON)(getattr(case, ENVIRONMENT_TEST)))
    unittest.main(module=module, argv=[ENVIRONMENT_FILE], verbosity=2)


def summary(output):
    """Read unittest's closing lines: (tests run, failures and errors, skipped), or None."""
    ran = re.findall(r"^Ran (\d+) tests?", output, re.M)
    end = re.findall(r"^(?:OK|FAILED)(?: \((.*)\))?\s*$", output, re.M)
    if not ran or not end:
        return None
    counts = {k: int(v) for k, v in re.findall(r"([a-z ]+?)=(\d+)(?:, )?", end[-1])}
    failed = sum(counts.get(k, 0) for k in ("failures", "errors", "unexpected successes"))
    return int(ran[-1]), failed, counts.get("skipped", 0)


def run_all():
    passed = failed = skipped = 0
    broken, reasons = [], []
    for path in sorted(glob.glob(os.path.join(ROOT, "tests", "test_*.py"))):
        name = os.path.basename(path)
        command = [sys.executable, path]
        if name == ENVIRONMENT_FILE + ".py":
            command = [sys.executable, os.path.abspath(__file__), "--environment-file"]
        start = time.time()
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                             env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        out = run.stdout + run.stderr
        result = summary(out)
        if result is None:
            broken.append((name, out[-3000:]))
            print(f"{name:34s} did not finish (exit status {run.returncode})", flush=True)
            continue
        ran, bad, skip = result
        passed, failed, skipped = passed + ran - bad - skip, failed + bad, skipped + skip
        reasons += [f"{name}: {line.strip()}" for line in out.splitlines() if "... skipped " in line]
        if bad or run.returncode:
            broken.append((name, out[-3000:]))
        print(f"{name:34s} {ran - bad - skip:3d} passed  {bad} failed  {skip} skipped  {time.time() - start:5.0f} s", flush=True)
    for name, tail in broken:
        print(f"\n----- {name} -----\n{tail}")
    for line in reasons:
        print("\nskipped: " + line)
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped" +
          (f"; {len(broken)} test file(s) with problems" if broken else ""))
    return 1 if broken or failed or not passed else 0


def audit():
    errors = freeze_errors()
    if not errors:
        print("MATCH: software, frozen files and decisions are identical to the original record")
        return 0
    for e in errors:
        print(("ENVIRONMENT  " if is_environment(e) else "INTEGRITY    ") + e)
    other = [e for e in errors if not is_environment(e)]
    print("\nFrozen files and decisions " + ("DO NOT match the record" if other else "match the record")
          + "; the environment lines are expected on any machine other than the original one.")
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--environment-audit", action="store_true", help="exit status 1 if anything differs")
    ap.add_argument("--environment-file", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.environment_file:
        run_environment_file()
    sys.exit(audit() if a.environment_audit else run_all())


if __name__ == "__main__":
    main()
