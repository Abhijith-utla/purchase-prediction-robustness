"""Phase 04: synthetic checks of src/ospi_pipeline.py (no OSPI data). Run: python3 -I tests/test_phase04_pipeline.py"""
import os, sys, unittest, warnings, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
import ospi_pipeline as P
from sklearn.metrics import average_precision_score
def frame(n=700, seed=0):
    r = np.random.RandomState(seed); d = {}
    for c in P.NUM_LOG: d[c] = np.where(r.uniform(size=n) < .4, 0, r.exponential(20, size=n))
    for c in P.NUM_RAW: d[c] = r.uniform(0, .2, size=n)
    d["Month"] = r.choice(["Feb", "Mar", "May", "Nov"], n); d["OperatingSystems"] = r.randint(1, 5, n); d["Browser"] = r.randint(1, 6, n); d["Region"] = r.randint(1, 4, n)
    d["TrafficType"] = r.randint(1, 8, n); d["VisitorType"] = r.choice(["New_Visitor", "Returning_Visitor", "Other"], n); d["Weekend"] = r.choice(["TRUE", "FALSE"], n)
    X = pd.DataFrame(d); y = (r.uniform(size=n) < 1 / (1 + np.exp(-(0.08 * X.PageValues + 3 * X.ExitRates - 2)))).astype(int); return X, y
class T(unittest.TestCase):
    def test_all_models_panels_run_and_predict_with_masked_cells(self):
        warnings.simplefilter("ignore"); X, y = frame(); tr, te = np.arange(500), np.arange(500, 700)
        for panel in ("NPV", "FULL"):
            Xte = X.iloc[te].copy(); Xte.loc[Xte.index[::2], "ExitRates"] = np.nan; Xte.loc[Xte.index[::3], "Month"] = np.nan
            if panel == "FULL": Xte.loc[Xte.index[::2], "PageValues"] = np.nan
            for m in ("dummy", "lr", "rf", "xgb"):
                prm = P.search_space(m)[0]
                if m == "rf": prm = dict(prm, max_features="sqrt")
                pipe = P.make_pipeline(m, panel, prm).fit(X.iloc[tr][P.PANELS[panel]], y[tr]); s = pipe.predict_proba(Xte[P.PANELS[panel]])[:, 1]
                self.assertEqual(len(s), 200); self.assertTrue(np.isfinite(s).all())
            for m in ("rf", "xgb"):                                                    # S1 native NaN: complete-data training, NaN at inference
                pipe = P.make_pipeline(m, panel, treatment="native_nan").fit(X.iloc[tr][P.PANELS[panel]], y[tr]); self.assertTrue(np.isfinite(pipe.predict_proba(Xte[P.PANELS[panel]])[:, 1]).all())
        with self.assertRaises(ValueError): P.make_pipeline("lr", "NPV", treatment="native_nan")
    def test_panels_and_nominal_encoding(self):
        self.assertNotIn("PageValues", P.PANELS["NPV"]); self.assertIn("PageValues", P.PANELS["FULL"]); self.assertEqual(len(P.PANELS["NPV"]), 16); self.assertEqual(len(P.PANELS["FULL"]), 17)
        for c in ("OperatingSystems", "Browser", "Region", "TrafficType", "Month", "VisitorType", "Weekend"): self.assertIn(c, P.NOMINAL)            # codes are identifiers
        X, y = frame(); pre = P.preprocessor("FULL").fit(X[P.PANELS["FULL"]]); names = list(pre.get_feature_names_out())
        self.assertTrue(any(n.startswith("Browser_") for n in names)); self.assertNotIn("Browser", names)
    def test_fit_scope_training_rows_only(self):
        X, y = frame(); tr = np.arange(500); a = P.make_pipeline("lr", "FULL", {"C": 1.0}).fit(X.iloc[tr][P.PANELS["FULL"]], y[tr])
        X2 = X.copy(); X2.iloc[500:, :] = X2.iloc[500:, :].copy().assign(PageValues=1e6, ExitRates=0.2)                    # perturb non-training rows
        b = P.make_pipeline("lr", "FULL", {"C": 1.0}).fit(X2.iloc[tr][P.PANELS["FULL"]], y[tr])
        sa = a.named_steps["pre"].named_transformers_["nl"].named_steps["sc"].mean_; sb = b.named_steps["pre"].named_transformers_["nl"].named_steps["sc"].mean_
        self.assertTrue(np.array_equal(sa, sb)); self.assertTrue(np.array_equal(a.named_steps["clf"].coef_, b.named_steps["clf"].coef_))
    def test_budget_equal_and_deterministic(self):
        self.assertEqual({m: len(P.search_space(m)) for m in ("lr", "rf", "xgb")}, {"lr": 12, "rf": 12, "xgb": 12}); self.assertEqual(P.search_space("xgb"), P.search_space("xgb")); self.assertEqual(len(P.search_space("dummy")), 1)
        self.assertTrue(all(c["max_depth"] in (2, 3, 4, 6) for c in P.search_space("xgb")))
    def test_balanced_levels(self):
        import collections
        for m, dims in (("xgb", ["max_depth", "learning_rate", "n_estimators", "colsample_bytree", "min_child_weight"]), ("rf", ["max_depth", "min_samples_leaf", "max_features"])):
            ss = P.search_space(m)
            for d in dims:
                c = collections.Counter(repr(x[d]) for x in ss); self.assertLessEqual(max(c.values()) - min(c.values()), 2, (m, d, dict(c)))
                self.assertGreaterEqual(len(c), 2)
        self.assertEqual(P.complexity("xgb", {"max_depth": 2, "n_estimators": 200}), 400)
    def test_determinism_and_dummy_ap(self):
        warnings.simplefilter("ignore"); X, y = frame(); tr = np.arange(500); te = np.arange(500, 700); prm = dict(P.search_space("xgb")[0])
        p1 = P.make_pipeline("xgb", "NPV", prm).fit(X.iloc[tr][P.PANELS["NPV"]], y[tr]).predict_proba(X.iloc[te][P.PANELS["NPV"]]); p2 = P.make_pipeline("xgb", "NPV", prm).fit(X.iloc[tr][P.PANELS["NPV"]], y[tr]).predict_proba(X.iloc[te][P.PANELS["NPV"]])
        self.assertTrue(np.array_equal(p1, p2))
        d = P.make_pipeline("dummy", "NPV").fit(X.iloc[tr][P.PANELS["NPV"]], y[tr]).predict_proba(X.iloc[te][P.PANELS["NPV"]])[:, 1]; self.assertAlmostEqual(average_precision_score(y[te], d), y[te].mean(), places=9)
if __name__ == "__main__": unittest.main(verbosity=2)
