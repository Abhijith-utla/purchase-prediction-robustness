"""Phase 04: empirical behavior of the installed estimators on SYNTHETIC data only (no OSPI data, no dev/test rows).
Records how each model handles NaN at inference when trained on complete data; checks the common-preprocessing front end.
Run: python3 -I tests/test_phase04_missing_behavior.py  -> results/phase04/missing_behavior.json"""
import json, os, sys, warnings, unittest
import numpy as np, sklearn, xgboost
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "numpy": np.__version__}
def data(n=4000, seed=0):
    r = np.random.RandomState(seed); X = r.normal(size=(n, 3)); z = 2.0 * X[:, 0] + 0.5 * X[:, 1] - 1.5
    y = (r.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(int); return X, y
def probe(name, make, X, y, train_nan=False):
    Xtr = X.copy()
    if train_nan: Xtr[np.random.RandomState(1).uniform(size=len(Xtr)) < 0.2, 0] = np.nan
    try: m = make().fit(Xtr, y)
    except Exception as e: return {"fit_error": type(e).__name__}
    res = {}
    def pp(Z):
        try: return m.predict_proba(Z)[:, 1]
        except Exception as e: return type(e).__name__
    Xn = X.copy(); Xn[:, 0] = np.nan
    pn = pp(Xn)
    if isinstance(pn, str): return {"predict_nan_error": pn}
    lo = X.copy(); lo[:, 0] = np.nanmin(Xtr[:, 0]); hi = X.copy(); hi[:, 0] = np.nanmax(Xtr[:, 0]); mu = X.copy(); mu[:, 0] = np.nanmean(Xtr[:, 0])
    p_lo, p_hi, p_mu = pp(lo), pp(hi), pp(mu)
    res.update(mean_p_nan=round(float(pn.mean()), 4), mean_p_x0_min=round(float(p_lo.mean()), 4), mean_p_x0_max=round(float(p_hi.mean()), 4), mean_p_x0_trainmean=round(float(p_mu.mean()), 4),
               frac_nan_closer_to_min_than_max=round(float((np.abs(pn - p_lo) < np.abs(pn - p_hi)).mean()), 4), mean_abs_diff_nan_vs_trainmean=round(float(np.abs(pn - p_mu).mean()), 4), pred_uses_x0=round(float(np.abs(p_hi - p_lo).mean()), 4))
    return res
class T(unittest.TestCase):
    def test_native_nan_behavior_trained_on_complete_data(self):
        X, y = data(); warnings.simplefilter("ignore")
        mk = {"dummy_prior": lambda: DummyClassifier(strategy="prior"),
              "logreg_l2": lambda: LogisticRegression(max_iter=2000),
              "rf": lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=0, n_jobs=1),
              "xgb_hist": lambda: XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, tree_method="hist", random_state=0, n_jobs=1)}
        OUT["trained_on_complete_data"] = {k: probe(k, f, X, y) for k, f in mk.items()}
        OUT["trained_with_20pct_NaN_in_x0"] = {k: probe(k, mk[k], X, y, True) for k in ("rf", "xgb_hist", "logreg_l2")}
        seeds = {}
        for k in ("rf", "xgb_hist"):
            seeds[k] = [probe(k, mk[k], *data(4000, sd))["frac_nan_closer_to_min_than_max"] for sd in range(5)]
        OUT["complete_data_5_synthetic_datasets_frac_NaN_routed_like_min"] = seeds
        self.assertEqual(OUT["trained_on_complete_data"]["logreg_l2"]["predict_nan_error"], "ValueError")     # LR rejects NaN
        self.assertNotIn("fit_error", OUT["trained_on_complete_data"]["rf"]); self.assertNotIn("predict_nan_error", OUT["trained_on_complete_data"]["rf"])
        self.assertNotIn("predict_nan_error", OUT["trained_on_complete_data"]["xgb_hist"])
    def test_dummy_constant_scores_ap_equals_prevalence(self):
        X, y = data(); d = DummyClassifier(strategy="prior").fit(X, y); s = d.predict_proba(X)[:, 1]
        self.assertEqual(len(set(s.tolist())), 1); ap = average_precision_score(y, s); OUT["dummy_ap_equals_prevalence"] = {"ap": round(float(ap), 6), "prevalence": round(float(y.mean()), 6)}
        self.assertAlmostEqual(ap, y.mean(), places=9)
    def test_common_preprocessing_front_end(self):
        r = np.random.RandomState(0); n = 500
        num = np.abs(r.normal(size=(n, 3))) * [1, 100, 1000]; cat = r.randint(1, 5, size=(n, 2)).astype(float)
        X = np.hstack([num, cat]); y = (r.uniform(size=n) < .2).astype(int)
        def pre():
            return ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="mean")), ("log", FunctionTransformer(np.log1p, validate=False)), ("sc", StandardScaler())]), [0, 1, 2]),
                                      ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), [3, 4])])
        Xtr, Xte = X[:400].copy(), X[400:].copy(); Xte[:, 1] = np.nan; Xte[::3, 3] = np.nan
        p = pre().fit(Xtr); Z = p.transform(Xte); self.assertFalse(np.isnan(Z).any())
        Xu = Xte.copy(); Xu[0, 4] = 99.0; Zu = p.transform(Xu)                           # unseen category -> all-zero one-hot block
        self.assertEqual(float(Zu[0, -len(p.named_transformers_["cat"].named_steps["oh"].categories_[1]):].sum()), 0.0)
        # fit scope: statistics come from the training rows only
        self.assertAlmostEqual(float(p.named_transformers_["num"].named_steps["imp"].statistics_[1]), float(Xtr[:, 1].mean()), places=9)
        OUT["common_front_end"] = {"ok": True, "unseen_category_to_zero_block": True, "imputer_fit_on_training_only": True}
    @classmethod
    def tearDownClass(cls):
        os.makedirs(os.path.join(ROOT, "results/phase04"), exist_ok=True); json.dump(OUT, open(os.path.join(ROOT, "results/phase04/missing_behavior.json"), "w"), indent=1)
if __name__ == "__main__": unittest.main(verbosity=2)
