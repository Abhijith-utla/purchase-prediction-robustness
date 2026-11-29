# Phase 06 freeze sequence (three separate steps; no test data informs any of them)

## 1. Phase 07 methodological freeze (decided in advance; contains rules, not development results)
Hypotheses and their contrast definitions; fixed margins (0.02, 0.02, 0.05 AP; D-0077); hyperparameter search spaces and budget (`configs/phase04_search_space.json`); preprocessing and treatments (primary, S1, S2); corruption conditions, masks rules and seeds (`configs/phase05_corruption.json`); metrics, threshold rule (learned models: F1-maximizing on pooled stage-1 OOF predictions of the selected configuration; Dummy: all positive), statistical procedures and families (`configs/phase06_statistics.json`); failure rules (failed fits, undefined metrics, single-class replicates); the **permitted development diagnostics** (nested CV and optimism, precision analysis, optional training-seed diagnostic, development-fold corruption pilots); the nested-CV fallback. The freeze file records hashes of all configuration and code files and the environment versions. Nothing from Phase 08 needs to exist for Phase 08 to begin.

## 2. Phase 08 development execution (uses only development data; produces values, never changes rules)
Model selection per (model, panel); nested development evaluation; **pair orientation** from nested clean AP; **thresholds** from stage-1 OOF predictions of the selected configurations; final refits on all development rows; S1/S2 pipelines (equal clean predictions verified); development-only precision analysis (smallest resolvable paired difference) used only to state what the study can realistically resolve; verification of the fitted pipelines and of the corruption machinery on development folds. Deviations from the freeze are logged and decided by the human before test access.

## 3. Final execution lock (before any protected test access)
Selected configurations; fitted-pipeline hashes; thresholds; pair orientations; code revision, environment and configuration hashes; the complete condition manifest (conditions, mask rules and the stored-mask plan for the test sessions); the frozen analysis scripts. Locked by the human's explicit authorization. Only then are the test features copied from the vault, masks generated once and stored, predictions saved and hashed, and the human runs the scorer.

## Dependencies
Phase 07 needs Phase 06 approval; Phase 08 needs the Phase 07 freeze; the lock needs Phase 08 outputs and human sign-off. No step uses test features or labels; later analyses after the reveal are exploratory.

## Status (Phase 07)
Step 1 is executed as `configs/protocol_v1.json` + `phases/07/protocol.md` + `phases/07/experiment_manifest.csv` + `phases/07/freeze_record.json` (pending human approval). This file remains the sequence description.
