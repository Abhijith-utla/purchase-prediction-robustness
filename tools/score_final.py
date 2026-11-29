#!/usr/bin/env python3
"""HUMAN custodian only (vault mounted). Verifies lock + committed predictions + git checkpoint + label-file hash, then computes ALL registered results from the committed predictions. Writes aggregate results only to results/final_scores/.
Usage: python3 tools/score_final.py --labels /Volumes/CS6375_vault/test_labels.csv --commitment-sha <sha printed by the prediction batch>"""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tools"))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[k] = "1"
import ospi_final as F, ospi_score as SC
ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--commitment-sha", required=True); a = ap.parse_args()
out = SC.run_scoring(F.Cfg(), a.labels, a.commitment_sha); print("SCORING COMPLETE. Aggregate results: results/final_scores/final_results_tables.md and final_results.json (no labels were written). Unmount the vault now.")
