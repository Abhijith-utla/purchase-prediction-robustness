#!/usr/bin/env python3
"""HUMAN custodian only: authorize release of the test features and execution of the locked PREDICTION batch. Binds the authorization to the exact lock hash. Does not authorize scoring (scoring is the custodian's own act with --commitment-sha).
Usage: python3 tools/authorize_final.py --lock-sha <sha from phases/09/final_lock.json> --i-am-the-test-custodian"""
import argparse, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tools"))
import ospi_final as F
ap = argparse.ArgumentParser(); ap.add_argument("--lock-sha", required=True); ap.add_argument("--i-am-the-test-custodian", action="store_true"); a = ap.parse_args(); cfg = F.Cfg()
if not a.i_am_the_test_custodian: sys.exit("refused: pass --i-am-the-test-custodian")
E = F.verify_lock(cfg)
if E: sys.exit("refused: lock invalid: " + "; ".join(E[:5]))
if F.lock_sha(cfg) != a.lock_sha: sys.exit("refused: the lock hash you typed does not match the lock")
if os.path.exists(cfg.auth): sys.exit("refused: an authorization already exists")
json.dump({"lock_sha256": a.lock_sha, "authorized_by": "human custodian", "scope": "release of test features and execution of the locked predictions batch only; scoring is a separate custodian act", "authorized_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(cfg.auth, "w"), indent=1); print("authorization written:", cfg.auth)
