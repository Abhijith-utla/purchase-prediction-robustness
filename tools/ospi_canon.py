"""Canonical typed representation of OSPI predictor rows (used for duplicate grouping). Shared by audit_features, make_split, verify_split.
0 and 0.0 and -0.0 and '0.00' map to the same value; booleans and strings are normalised; non-finite or non-integral integer codes are rejected."""
import math
HEADER = ["Administrative","Administrative_Duration","Informational","Informational_Duration","ProductRelated","ProductRelated_Duration","BounceRates","ExitRates","PageValues","SpecialDay","Month","OperatingSystems","Browser","Region","TrafficType","VisitorType","Weekend","Revenue"]
INT_COLS = {"Administrative","Informational","ProductRelated","OperatingSystems","Browser","Region","TrafficType"}
FLOAT_COLS = {"Administrative_Duration","Informational_Duration","ProductRelated_Duration","BounceRates","ExitRates","PageValues","SpecialDay"}
STR_COLS = {"Month","VisitorType"}
BOOL_COLS = {"Weekend"}
def typed(name, x):
    x = x.strip()
    if name in INT_COLS:
        v = float(x)
        if not math.isfinite(v) or not v.is_integer(): raise ValueError("bad int " + name)
        return int(v)
    if name in FLOAT_COLS:
        v = float(x)
        if not math.isfinite(v): raise ValueError("bad float " + name)
        return v + 0.0                                   # -0.0 + 0.0 == 0.0
    if name in BOOL_COLS:
        u = x.upper()
        if u not in ("TRUE", "FALSE"): raise ValueError("bad bool")
        return u == "TRUE"
    if name in STR_COLS:
        if not x: raise ValueError("empty str")
        return x
    raise KeyError(name)
def key(header, row, exclude=("Revenue",)):
    """Typed tuple of the predictors (header order), excluding the named columns."""
    return tuple(typed(h, v) for h, v in zip(header, row) if h not in exclude)
def key17(header, row): return key(header, row, ("Revenue",))
def key16(header, row): return key(header, row, ("Revenue", "PageValues"))      # primary no-PageValues panel
