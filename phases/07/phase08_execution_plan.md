# Exact Phase 08 execution plan (development data only; written in Phase 07, not executed)

Prerequisite: human approval of Phase 07. Uses only `data/development/dev.csv` (verify `dev_csv_sha256`, `manifest_sha256` first; assert every row_id is in the dev partition). Never touches `data/protected/` or the vault. Every command runs through `python3 tools/run_logged.py <name> -- <cmd>`. Rules do not change in Phase 08; values do not feed back into margins, conditions, levels, seeds or search spaces.

| Step | Work | Manifest ids | Output | Gate |
|---|---|---|---|---|
| 0 | Implement `tools/run_phase08.py` (manifest-driven, uses `src/ospi_runner.py`, 6 workers max, resumable); synthetic dry run of the runner on the real manifest with a stub model; re-validate | all | code + log | `validate_manifest.py` PASS; tests PASS |
| 1 | Real timing pilot: 1 fit per (model, panel) of the slowest and median RF config, XGB, LR on fold 0; update `compute_budget.md` (estimates only) | subset of SEL | timings | human informed if projected wall time > 8 h |
| 2 | Selection fits, NPV first: RF/XGB/LR x 12 configs x 5 folds; Dummy; store fold predictions | SEL.NPV.*, then SEL.FULL.* (370) | OOF predictions, SELCFG | zero FAILED among selected configs |
| 3 | Selection decisions (float64 mean clean AP; exact-tie rules) and thresholds (F1 on pooled OOF; Dummy 0.0) | SELCFG.* (8) + THR.* (8) = 16 rows | JSON | thresholds never use test data |
| 4 | Nested CV, NPV first: 5 outer x 4 inner x 12 configs; outer refits; orientation | NIN.NPV.*, NOUT.NPV.*, ORIENT.NPV; then FULL unless the human records the NPV-only fallback | nested AP, optimism both ways, pair orientation | complete 3 pairs oriented |
| 5 | Final refits on all 9,864 dev rows (8 base, 4 S1, 6 S2); verify S1/S2 clean predictions vs base | FITF.* (18) | fitted-pipeline hashes | all DONE |
| 6 | Development pilot of corruption machinery (NPV mandatory) from nested outer-fold models; store masks once per outer fold with fingerprints; check realized counts and alignment | DPILOT.NPV.* (280) | pilot predictions, mask records | alignment/finiteness checks PASS |
| 7 | Development-only precision analysis (smallest resolvable paired difference); report what is resolvable, margins unchanged | PREC.NPV | `results/dev/precision_NPV.json` | none |
| 8 | Optional, only if time remains: FULL pilot (300), training-seed diagnostic (100) | DPILOT.FULL.*, SEED.* | diagnostics | skipped without penalty |
| 9 | Write `phases/08/report.md`, registers, completeness check `validate_manifest.py --ledger ... --require-tiers dev_mandatory`; independent reviewer; **stop for human approval** | - | review | zero MISSING/FAILED in dev_mandatory |

Then (after Phase 08 approval) the **final execution lock** (stage 3) is prepared in Phase 09 context: selected configs, thresholds, orientations, fitted-pipeline hashes, code/environment hashes, the 1,440-row final manifest with stored-mask plan; it requires the human's explicit authorization and the manual custody step before test features leave the vault.

Failure handling in Phase 08: FAILED fit -> logged, excluded from selection, never imputed; all configs of a (model, panel) failed -> stop and report; ConvergenceWarning -> logged only; MISSING mandatory result -> rerun from the ledger (cache makes completed work free); any rule deviation -> logged in `registers/decisions.csv` and decided by the human before the lock.
Resource rules: at most 6 workers, one thread per worker, NPV before FULL, required before optional; RF dominates cost (about 4.4 h CPU for stage 1 and about 13 h for full nested CV at the benchmark proxy); the fallback is a human decision, not automatic.
