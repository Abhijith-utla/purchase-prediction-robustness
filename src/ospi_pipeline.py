"""Phase 04 model pipelines for OSPI (frozen in Phase 07, pending human approval). No data is loaded here.
Common preprocessing for every model: training-fold imputation -> log1p on non-negative skewed numerics -> standardisation -> one-hot of nominal codes.
All statistics are fitted inside the training fold because everything lives in one sklearn Pipeline that is fit on training rows only."""
import itertools, json, numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
NUM_LOG = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration", "ProductRelated", "ProductRelated_Duration", "PageValues"]
NUM_RAW = ["BounceRates", "ExitRates", "SpecialDay"]
NOMINAL = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]   # integer codes are identifiers, not ordinal
PANELS = {"NPV": [c for c in NUM_LOG if c != "PageValues"] + NUM_RAW + NOMINAL, "FULL": NUM_LOG + NUM_RAW + NOMINAL}
MODEL_SEED = 42; SEARCH_SEED = 42; N_CONFIGS = 12
def _log1p(X): return np.log1p(X)
def preprocessor(panel, treatment="impute_train_mean_mode"):
    cols = PANELS[panel]; nl = [c for c in NUM_LOG if c in cols]
    if treatment == "impute_train_mean_mode":       # primary, common to all models (D-0024)
        num_log = Pipeline([("imp", SimpleImputer(strategy="mean")), ("log", FunctionTransformer(_log1p, validate=False, feature_names_out="one-to-one")), ("sc", StandardScaler())])
        num_raw = Pipeline([("imp", SimpleImputer(strategy="mean")), ("sc", StandardScaler())])
        nom = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    elif treatment == "native_nan":                 # sensitivity S1 (RF, XGBoost only): NaN passes through numerics; unseen/NaN nominal -> all-zero one-hot block
        num_log = Pipeline([("log", FunctionTransformer(_log1p, validate=False, feature_names_out="one-to-one")), ("sc", StandardScaler())])
        num_raw = Pipeline([("sc", StandardScaler())])
        nom = Pipeline([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    elif treatment == "median_mode":                # sensitivity S2 (LR, RF, XGBoost): training-fold median for numerics, most frequent for nominal IDs (zero-like fill for zero-inflated columns)
        num_log = Pipeline([("imp", SimpleImputer(strategy="median")), ("log", FunctionTransformer(_log1p, validate=False, feature_names_out="one-to-one")), ("sc", StandardScaler())])
        num_raw = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        nom = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    else: raise ValueError(treatment)
    return ColumnTransformer([("nl", num_log, nl), ("nr", num_raw, NUM_RAW), ("nom", nom, NOMINAL)], remainder="drop", verbose_feature_names_out=False)
def classifier(model, params=None):
    p = dict(params or {})
    if model == "dummy": return DummyClassifier(strategy="prior")
    if model == "lr": return LogisticRegression(penalty="l2", solver="lbfgs", max_iter=5000, **p)
    if model == "rf": return RandomForestClassifier(n_estimators=500, criterion="gini", bootstrap=True, random_state=MODEL_SEED, n_jobs=1, **p)
    if model == "xgb": return XGBClassifier(objective="binary:logistic", tree_method="hist", subsample=0.8, reg_lambda=1.0, gamma=0.0, random_state=MODEL_SEED, n_jobs=1, **p)
    raise ValueError(model)
def make_pipeline(model, panel, params=None, treatment="impute_train_mean_mode"):
    if treatment == "native_nan" and model not in ("rf", "xgb"): raise ValueError("native NaN treatment applies to RF and XGBoost only")
    if treatment == "median_mode" and model == "dummy": raise ValueError("S2 applies to LR, RF and XGBoost (Dummy ignores features)")
    return Pipeline([("pre", preprocessor(panel, treatment)), ("clf", classifier(model, params))])
def search_space(model):
    """12 configurations per learned model (equal budget): LR full 1-D grid; RF and XGB seeded samples without replacement from a pre-specified grid."""
    if model == "dummy": return [{}]
    if model == "lr": return [{"C": float(c)} for c in np.logspace(-3, 2, N_CONFIGS)]
    if model == "rf": grid = [dict(max_depth=d, min_samples_leaf=l, max_features=f) for d, l, f in itertools.product([6, 12, None], [1, 3, 10], ["sqrt", 0.5])]
    elif model == "xgb": grid = [dict(max_depth=d, learning_rate=lr, n_estimators=n, colsample_bytree=cs, min_child_weight=mc) for d, lr, n, cs, mc in itertools.product([2, 3, 4, 6], [0.03, 0.1], [200, 500], [0.6, 1.0], [1, 5])]
    else: raise ValueError(model)
    return balanced_sample(grid, N_CONFIGS, SEARCH_SEED)
def balanced_sample(grid, k, seed):
    """Seeded greedy balanced design: each step adds the grid point whose parameter levels are least used so far (every level of every parameter appears about equally often)."""
    order = list(np.random.RandomState(seed).permutation(len(grid))); counts = {}; chosen = []
    for _ in range(k):
        best, best_score = None, None
        for i in order:
            if i in chosen: continue
            sc = sum((counts.get((n, repr(v)), 0) + 1) ** 2 for n, v in grid[i].items())
            if best is None or sc < best_score: best, best_score = i, sc
        chosen.append(best)
        for n, v in grid[best].items(): counts[(n, repr(v))] = counts.get((n, repr(v)), 0) + 1
    return [grid[i] for i in sorted(chosen)]
def complexity(model, prm):
    """Tie-break scalar (lower = simpler), used only for EXACT ties of the unrounded mean clean AP (no tolerance); remaining ties -> earlier configuration."""
    if model == "lr": return prm["C"]
    if model == "rf": return (30 if prm["max_depth"] is None else prm["max_depth"]) / prm["min_samples_leaf"]
    if model == "xgb": return prm["max_depth"] * prm["n_estimators"]
    return 0.0
if __name__ == "__main__":
    json.dump({m: search_space(m) for m in ("dummy", "lr", "rf", "xgb")}, open("configs/phase04_search_space.json", "w"), indent=1); print("wrote configs/phase04_search_space.json")
