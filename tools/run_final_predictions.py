#!/usr/bin/env python3
"""Locked prediction batch: 1,440 prediction artifacts from the frozen fitted pipelines on the exported test features. NO label access, no metrics, no training. Requires the lock, the human authorization and the registered feature-file hash.
Writes results/final_predictions/** and results/ledger/final_predictions.jsonl, then the prediction commitment (COMMITMENT.json)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tools"))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[k] = "1"
import ospi_final as F
c = F.run_predictions(F.Cfg()); print("PREDICTIONS COMMITTED:", c["n_predictions"], "artifacts; commitment_sha256", c["commitment_sha256"]); print("Next: git add results/final_predictions results/ledger/final_predictions.jsonl && git commit, BEFORE the vault is opened.")
