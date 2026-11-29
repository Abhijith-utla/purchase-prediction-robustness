#!/usr/bin/env python3
"""HUMAN custodian only, AFTER a scorer failure that occurred after label contact: amend the lock for scorer-tooling fixes ONLY (src/ospi_score.py, tools/score_final.py).
The amendment is refused if anything else differs from the lock the predictions were committed under, or if scoring already completed. Predictions and the commitment are never touched.
Usage: python3 tools/amend_lock.py --reason "<what tooling defect was fixed>" --i-am-the-test-custodian"""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tools"))
import ospi_final as F
ap = argparse.ArgumentParser(); ap.add_argument("--reason", required=True); ap.add_argument("--i-am-the-test-custodian", action="store_true"); a = ap.parse_args()
if not a.i_am_the_test_custodian: sys.exit("refused: pass --i-am-the-test-custodian")
r = F.amend_lock(F.Cfg(), a.reason); print("lock amended; changed files:", r["changed_code_files"]); print("new lock", r["new_lock_sha256"]); print("Log the amendment (decision register) and commit phases/09/final_lock.json, final_lock_original.json, lock_amendment.json before rerunning the scorer.")
