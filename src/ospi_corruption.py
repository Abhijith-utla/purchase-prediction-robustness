"""Phase 05 corruption of RAW input features (applied before preprocessing). Frozen in Phase 07 (pending human approval). No data loaded here.
Masks depend only on (root seed, stream, seed index, feature, row ids): never on labels, predictions or feature values."""
import json, os, hashlib, numpy as np, pandas as pd
def _jl(p):
    with open(p) as _f: return json.load(_f)
CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "phase05_corruption.json")
CFG = _jl(CFG_PATH)
FEATS = CFG["behavioral_features_canonical_order"]; FIDX = {f: i for i, f in enumerate(FEATS)}      # fixed global index: adding PageValues never shifts another feature's stream
ROOT = CFG["root_seed"]; ST = CFG["streams"]
def eligible(panel): return list(CFG["panels"][panel]["eligible"])
def n_mask(rho, n): return int(np.floor(rho * n + 0.5))
def _check_ids(row_ids):
    rid = np.asarray(row_ids)
    if len(set(rid.tolist())) != len(rid): raise ValueError("row_ids must be unique (a mask is a function of the evaluated id set)")
    return rid
def _rid_sha(row_ids): return hashlib.sha256(np.asarray(row_ids, dtype=np.int64).tobytes()).hexdigest()
def _tag(M, row_ids): M.attrs["rid_sha"] = _rid_sha(row_ids); M.attrs["row_ids"] = np.asarray(row_ids).copy(); return M
def _order(row_ids, stream, seed_idx, feat):
    """Priority order of the evaluated rows for one (seed, feature): derived from sorted row ids so it is invariant to row order."""
    rid = _check_ids(row_ids); srt = np.argsort(rid, kind="stable")
    u = np.random.Generator(np.random.PCG64(np.random.SeedSequence([ROOT, stream, int(seed_idx), FIDX[feat]]))).random(len(rid))
    pri = np.empty(len(rid)); pri[srt] = u                              # row with k-th smallest row id gets the k-th draw
    return np.argsort(pri, kind="stable")                               # positions (in input order) from highest to lowest masking priority
def random_cell_mask(row_ids, panel, rho, seed_idx):
    """Boolean DataFrame (rows x eligible features), True = unavailable. Exact count m = floor(rho*n+0.5) per column; nested across rho for a fixed seed."""
    _check_ids(row_ids); n = len(row_ids); cols = eligible(panel); M = np.zeros((n, len(cols)), dtype=bool)
    if rho > 0:
        m = n_mask(rho, n)
        for j, f in enumerate(cols): M[_order(row_ids, ST["random_cell_mask"], seed_idx, f)[:m], j] = True
    return _tag(pd.DataFrame(M, columns=cols), row_ids)
def group_outage_mask(row_ids, panel, group):
    feats = CFG["group_outages"][group]
    if panel not in CFG["group_outage_panels"][group]: raise ValueError(f"outage '{group}' is not defined for panel {panel}")
    cols = eligible(panel); M = pd.DataFrame(False, index=range(len(row_ids)), columns=cols)
    for f in feats: M[f] = True
    return _tag(M, row_ids)
def all_subsets(panel, k):
    """O1: every same-size subset of the panel's eligible features, in lexicographic order of the canonical feature order (deterministic, no seed)."""
    import itertools
    cols = eligible(panel); return [tuple(c) for c in itertools.combinations(cols, k)]
def subset_outage_mask(row_ids, panel, features):
    """Outage of an explicit feature subset (O1 enumeration member or any semantic group)."""
    cols = eligible(panel); bad = [f for f in features if f not in cols]
    if bad: raise ValueError(f"features not eligible in panel {panel}: {bad}")
    M = pd.DataFrame(False, index=range(len(row_ids)), columns=cols)
    for f in features: M[f] = True
    return _tag(M, row_ids)
def apply_mask(X, mask):
    """Return a copy of the RAW feature frame with masked cells set to NaN (never zero). X must be indexed by the session `row_id`; its ACTUAL row order is compared with the row ids the mask was generated for (a separately supplied id array cannot guarantee alignment)."""
    ids = mask.attrs.get("row_ids")
    if ids is None: raise ValueError("mask carries no row ids")
    if len(X) != len(mask) or not np.array_equal(np.asarray(X.index.values), np.asarray(ids)): raise ValueError("feature-frame row order/ids differ from the mask's row ids")
    Z = X.copy()
    for f in mask.columns:
        col = Z[f].astype(float); col[mask[f].values] = np.nan; Z[f] = col
    return Z
def realized_summary(mask, rho=None, group=None):
    """Exact counts and denominators of a stored mask (realized, distinct from the nominal requested rate)."""
    n, k = mask.shape; per_col = mask.sum(axis=0).astype(int).to_dict()
    return {"nominal_rho": rho, "group": group, "n_rows": int(n), "n_eligible_features": int(k), "eligible_cells": int(n * k), "masked_cells": int(mask.values.sum()),
            "realized_fraction_of_eligible_cells": float(mask.values.mean()), "masked_per_column": per_col, "fingerprint": fingerprint(mask)}
def fingerprint(mask): return hashlib.sha256(np.packbits(mask.values.astype(np.uint8), axis=None).tobytes() + str(mask.shape).encode() + "|".join(mask.columns).encode() + mask.attrs.get("rid_sha", "").encode()).hexdigest()
def effective_proportions(panel, group=None, rho=None):
    cols = eligible(panel); npred = CFG["panels"][panel]["n_predictors"]; k = len(CFG["group_outages"][group]) if group else None
    frac_elig = (k / len(cols)) if group else rho
    return {"panel": panel, "fraction_of_eligible_behavioral_cells": round(frac_elig, 4), "fraction_of_all_predictor_cells": round(frac_elig * len(cols) / npred, 4), "n_eligible_features": len(cols), "n_predictors": npred}

# Contract: a mask is a function of (evaluated id set, condition). Generate it ONCE per (partition, condition), store it with its fingerprint, and reuse the stored mask for every model, panel, resample and bootstrap; never regenerate on a subset or chunk (the mask of a session changes with the evaluated set).
