#!/usr/bin/env python3
"""Build the Phase 09 final execution lock (agent-run; development data and file fingerprints only; no test access). Requires the Phase 07 validation to pass first."""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tools"))
import ospi_final as F, validate_manifest as V
cfg = F.Cfg(); hdr, rows = V.load_rows(cfg.manifest); P = F.jload(os.path.join(ROOT, "configs/protocol_v1.json"))
e = V.validate(P, hdr, rows) + V.config_checks(P) + V.freeze_checks(os.path.join(ROOT, "phases/07/freeze_record.json")) + V.completeness(rows, cfg.dev_ledger, ["dev_mandatory"])
if e: sys.exit("refusing to lock: " + "; ".join(e[:5]))
L = F.build_lock(cfg); print("lock written: phases/09/final_lock.json"); print("lock_sha256", L["lock_sha256"]); print("final prediction manifest rows", L["final_prediction_manifest"]["n_rows"], L["final_prediction_manifest"]["by_tier"])
