#!/usr/bin/env python3
"""Verify the final execution lock (and, with --commitment, the prediction commitment). Exit code 1 on any problem."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tools"))
import ospi_final as F
cfg = F.Cfg(); E = F.verify_lock(cfg)
if "--commitment" in sys.argv: E += F.verify_commitment(cfg, None, check_git=True)
print("LOCK" + (" + COMMITMENT" if "--commitment" in sys.argv else ""), "VALID" if not E else "INVALID"); [print("  ", e) for e in E[:20]]; sys.exit(1 if E else 0)
