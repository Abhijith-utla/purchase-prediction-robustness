"""Phase 08 synthetic END-TO-END test of the real execution workflow (runner, ledger, tasks, artifacts, completeness) on a tiny synthetic development set. No OSPI data, no protected data.
Uses the real manifest restricted to 2 configurations per learned model and the NPV-only nested profile; B=1000 bootstrap replicates (the registered minimum valid count)."""
import json, os, shutil, sys, tempfile, unittest, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np, pandas as pd
def make_dev(d, n=450, seed=0):
    r = np.random.RandomState(seed); c = {}
    for k in ("Administrative", "Administrative_Duration", "Informational", "Informational_Duration", "ProductRelated", "ProductRelated_Duration", "PageValues"): c[k] = np.where(r.uniform(size=n) < .4, 0, r.exponential(20, size=n))
    for k in ("BounceRates", "ExitRates", "SpecialDay"): c[k] = r.uniform(0, .2, size=n)
    c["Month"] = r.choice(["Feb", "Mar", "May", "Nov"], n); c["OperatingSystems"] = r.randint(1, 5, n); c["Browser"] = r.randint(1, 6, n); c["Region"] = r.randint(1, 4, n); c["TrafficType"] = r.randint(1, 8, n)
    c["VisitorType"] = r.choice(["New_Visitor", "Returning_Visitor", "Other"], n); c["Weekend"] = r.choice(["TRUE", "FALSE"], n); X = pd.DataFrame(c)
    y = (r.uniform(size=n) < 1 / (1 + np.exp(-(0.06 * X.PageValues + 4 * X.ExitRates + 0.01 * X.ProductRelated_Duration / 10 - 2.5)))).astype(int); ids = np.arange(100, 100 + n)
    X.insert(0, "row_id", ids); X["Revenue"] = np.where(y == 1, "TRUE", "FALSE"); X.to_csv(os.path.join(d, "dev.csv"), index=False)
    grp = np.arange(n) // 2; fold = np.array([(g * 7) % 5 for g in grp])                              # duplicate-pairs share a group and a fold
    pd.DataFrame({"row_id": ids, "partition": "dev", "group_id": grp, "dev_fold": fold}).to_csv(os.path.join(d, "split_manifest.csv"), index=False)
class TE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore"); cls.tmp = tempfile.mkdtemp(); cls.data = os.path.join(cls.tmp, "data"); os.makedirs(cls.data); make_dev(cls.data)
        os.environ["OSPI_DEV_DIR"] = cls.data
        import run_phase08 as RP, ospi_dev as D; cls.RP = RP; cls.D = D
        cls.runs = {}
        for name in ("A", "B"):
            out = os.path.join(cls.tmp, "out" + name); os.makedirs(out); os.environ["OSPI_OUT_ROOT"] = out; D._D.clear()
            cls.runs[name] = (out, RP.main(["--stage", "all", "--limit-configs", "2", "--workers", "3", "--profile", "nested_npv_only", "--B", "1000"]))
    @classmethod
    def tearDownClass(cls): os.environ.pop("OSPI_DEV_DIR", None); os.environ.pop("OSPI_OUT_ROOT", None); shutil.rmtree(cls.tmp, ignore_errors=True)
    def rows(self):
        import validate_manifest as V; hdr, rows = V.load_rows(os.path.join(ROOT, "phases/07/experiment_manifest.csv")); ids = {r["exp_id"] for r in rows if r["config_idx"] == "" or int(r["config_idx"]) < 2 or r["exp_id"].startswith("FIN.")}
        keep = [r for r in rows if r["exp_id"] in ids and not r["exp_id"].startswith("FIN.") and r["fallback_droppable"] != "yes" and r["optional"] != "yes"]
        for r in keep: r["depends_on"] = ";".join(d for d in r["depends_on"].split(";") if d in ids)
        return keep
    def test_all_stages_complete_without_failures(self):
        for name, (out, summ) in self.runs.items():
            for st, v in summ.items(): self.assertFalse(v["status"].get("FAILED") or v["status"].get("BLOCKED"), (name, st, v))
    def test_completeness_check_passes_on_real_ledger(self):
        import validate_manifest as V; out = self.runs["A"][0]; old = V.ROOT; V.ROOT = out
        try: self.assertEqual(V.completeness(self.rows(), os.path.join(out, "results/ledger/phase08.jsonl"), ["dev_mandatory"], "nested_npv_only"), [])
        finally: V.ROOT = old
    def test_independent_runs_produce_identical_artifacts(self):
        a, b = self.runs["A"][0], self.runs["B"][0]; n = 0
        for r in self.rows():
            pa, pb = os.path.join(a, r["artifact"]), os.path.join(b, r["artifact"]); self.assertTrue(os.path.exists(pa) and os.path.exists(pb), r["exp_id"])
            if r["kind"] != "final_refit": self.assertEqual(self.D.sha_file(pa), self.D.sha_file(pb), r["exp_id"]); n += 1        # joblib pickles checked separately by prediction equality below
        self.assertGreater(n, 400)
    def test_rerun_is_fully_cached_and_missing_artifact_is_rebuilt_identically(self):
        out = self.runs["A"][0]; os.environ["OSPI_OUT_ROOT"] = out; self.D._D.clear()
        s = self.RP.main(["--stage", "all", "--limit-configs", "2", "--workers", "3", "--profile", "nested_npv_only", "--B", "1000"])
        for st, v in s.items(): self.assertEqual(set(v["status"]), {"CACHED"}, (st, v))
        p = os.path.join(out, "results/dev/selection/SEL.NPV.lr.base.c00.f0.npz"); h = self.D.sha_file(p); os.remove(p)
        s = self.RP.main(["--stage", "sel", "--limit-configs", "2", "--workers", "2", "--profile", "nested_npv_only"]); self.assertEqual(self.D.sha_file(p), h); self.assertEqual(s["sel"]["status"].get("DONE"), 1)
    def test_fold_isolation_and_row_alignment(self):
        out = self.runs["A"][0]; X, y, fold, grp = self.D.data(); z = self.D.load_npz(os.path.join(out, "results/dev/selection/SEL.NPV.rf.base.c01.f3.npz"))
        self.assertTrue(np.array_equal(z["row_id"], fold.index.values[fold.values == 3])); self.assertEqual(int(z["n_train"]), int((fold.values != 3).sum()))
        z2 = self.D.load_npz(os.path.join(out, "results/dev/nested/NIN.NPV.rf.o1.i4.c00.npz")); self.assertTrue(np.array_equal(z2["row_id"], fold.index.values[fold.values == 4])); self.assertEqual(int(z2["n_train"]), int(((fold.values != 1) & (fold.values != 4)).sum()))
        n = self.D.load_npz(os.path.join(out, "results/dev/nested/NOUT.NPV.xgb.o2.npz")); p = self.D.load_npz(os.path.join(out, "results/dev/pilot/DPILOT.NPV.xgb.o2.clean.npz")); self.assertTrue(np.array_equal(n["row_id"], p["row_id"])); np.testing.assert_allclose(n["score"], p["score"])   # clean pilot equals the nested prediction
        for g in set(grp.values): self.assertEqual(fold[grp == g].nunique(), 1)
    def test_preprocessing_fit_scope_is_training_rows_only(self):
        X, y, fold, grp = self.D.data(); tr = fold.index.values[fold.values != 0]; pipe, w = self.D.fit("lr", "NPV", {"C": 1.0}, "impute_train_mean_mode", X, y, tr)
        sc = pipe.named_steps["pre"].named_transformers_["nr"].named_steps["sc"]; names = ["BounceRates", "ExitRates", "SpecialDay"]; np.testing.assert_allclose(sc.mean_, X.loc[tr, names].mean().values)
        self.assertFalse(np.allclose(sc.mean_, X[names].mean().values, atol=1e-12))                             # differs from full-sample statistics
    def test_mask_realized_counts_and_pilot_masks(self):
        out = self.runs["A"][0]; X, y, fold, grp = self.D.data(); z = self.D.load_npz(os.path.join(out, "results/dev/pilot/DPILOT.NPV.lr.o0.rand_0.20_s03.npz")); info = json.loads(str(z["mask_json"])); n = int((fold.values == 0).sum())
        self.assertEqual(set(info["masked_per_column"].values()), {int(np.floor(0.2 * n + 0.5))}); self.assertEqual(info["n_rows"], n)
        g = json.loads(str(self.D.load_npz(os.path.join(out, "results/dev/pilot/DPILOT.NPV.lr.o0.group_counts.npz"))["mask_json"])); self.assertEqual(g["masked_cells"], 3 * n)
    def test_threshold_orientation_and_selection_artifacts(self):
        out = self.runs["A"][0]; t = self.D.load_json(os.path.join(out, "results/dev/thresholds/THR.NPV.dummy.json")); self.assertEqual(t["threshold"], 0.0)
        o = self.D.load_json(os.path.join(out, "results/dev/orientation_NPV.json")); self.assertEqual(set(o["orientation"]), {"lr|rf", "lr|xgb", "rf|xgb"})
        s = self.D.load_json(os.path.join(out, "results/dev/selection/SELCFG.NPV.rf.json")); self.assertIn(s["selected_config"], (0, 1)); self.assertEqual(s["excluded_configs"], [])
        pr = self.D.load_json(os.path.join(out, "results/dev/precision_NPV.json")); self.assertIn("DEVELOPMENT", pr["label"]); self.assertEqual(len(pr["cells"]), 12)
    def test_s1_s2_clean_predictions_match_primary_without_missing(self):
        import joblib; out = self.runs["A"][0]; X, y, fold, grp = self.D.data(); ids = fold.index.values
        for m in ("rf", "xgb"):
            b = joblib.load(os.path.join(out, f"results/dev/final_models/FITF.NPV.{m}.base.joblib")); s1 = joblib.load(os.path.join(out, f"results/dev/final_models/FITF.NPV.{m}.s1.joblib")); s2 = joblib.load(os.path.join(out, f"results/dev/final_models/FITF.NPV.{m}.s2.joblib"))
            pb = self.D.predict(b["pipeline"], "NPV", X, ids); np.testing.assert_allclose(self.D.predict(s1["pipeline"], "NPV", X, ids), pb, atol=1e-9); np.testing.assert_allclose(self.D.predict(s2["pipeline"], "NPV", X, ids), pb, atol=1e-9)
if __name__ == "__main__": unittest.main(verbosity=2)
