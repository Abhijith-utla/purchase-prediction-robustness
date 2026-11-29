# results
| Path | Content |
|---|---|
| `final_scores/` | aggregate held-out results from the original one-time evaluation, with the scoring record |
| `final_predictions/` | commitment and mask records written before scoring (prediction files are not included) |
| `phase13/error_analysis.json` | error-analysis counts, subgroups and development examples |
| `published/` | the tables and figures as used in the report, their plotted values, the 40 development outer-fold scores, and `dev_ledger.jsonl` |

`published/dev_ledger.jsonl` is the original development run log: one line per experiment with the SHA-256 of its output. It is unchanged, and its hash is recorded in `phases/09/final_lock.json`. `scripts/compare_run.py` uses it to check a new full run.

One sentence in `final_scores/final_results_tables.md` calls all secondary analyses exploratory. That is wrong: H1 is the primary analysis, H2, H3 and the threshold metrics are pre-specified secondary analyses, and the report uses these labels. The file is left unchanged because its hash is part of the scoring record. An earlier protocol document in `phases/07/` also used the word exploratory for the threshold metrics and sensitivity analyses.
