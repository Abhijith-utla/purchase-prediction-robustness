"""Rebuild the study's development/test split from the public CSV.

This repeats the logic of tools/make_split.py, the original one-time split tool, without its
encrypted-volume requirement. tests/test_scripts.py checks that both produce identical bytes.
Labels are used only to stratify the split, and are never printed.
"""
import collections, csv, hashlib, io

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from ospi_canon import HEADER, key16, key17

SEED = 42       # group shuffling for both the test split and the development folds
N_FOLDS = 5     # fold 0 of a 5-fold split is the test set; development uses 5 folds


def _csv_bytes(rows):
    out = io.StringIO(newline="")
    csv.writer(out).writerows(rows)
    return out.getvalue().encode("utf-8")


def split(raw_bytes):
    """Return (files, info). `files` maps output names to bytes; `info` holds counts and checks."""
    reader = csv.reader(io.StringIO(raw_bytes.decode("utf-8"), newline=""))
    header = next(reader)
    rows = list(reader)
    if header != HEADER or any(len(r) != len(HEADER) for r in rows):
        raise ValueError("unexpected schema")
    if not {r[-1] for r in rows} <= {"TRUE", "FALSE"}:
        raise ValueError("unexpected target values")
    n = len(rows)
    y = np.array([r[-1] == "TRUE" for r in rows], dtype=int)

    # Sessions with identical values on the 16 predictors (PageValues excluded) share a group,
    # so no exact copy of a test row can appear in training.
    ids16, ids17 = {}, {}
    groups = np.array([ids16.setdefault(key16(header, r), len(ids16)) for r in rows])
    groups17 = np.array([ids17.setdefault(key17(header, r), len(ids17)) for r in rows])

    # StratifiedGroupKFold(shuffle=True) does not balance labels in the pinned scikit-learn,
    # so group ids are permuted with a fixed seed and the splitter runs with shuffle=False.
    shuffled = np.random.RandomState(SEED).permutation(len(ids16))[groups]
    splitter = StratifiedGroupKFold(N_FOLDS, shuffle=False)
    dev, test = (np.sort(i) for i in next(iter(splitter.split(np.zeros(n), y, shuffled))))
    fold = {}
    shuffled_dev = np.random.RandomState(SEED).permutation(len(ids16))[groups][dev]
    for k, (_, held) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=False).split(np.zeros(len(dev)), y[dev], shuffled_dev)):
        for j in held:
            fold[int(dev[j])] = k

    folds_per_group = collections.defaultdict(set)
    for i in dev:
        folds_per_group[int(groups17[i])].add(fold[int(i)])
    checks = {
        "partitions are disjoint and complete": set(dev) | set(test) == set(range(n)) and not set(dev) & set(test),
        "no group crosses development and test": not set(groups[dev]) & set(groups[test]),
        "no 17-predictor duplicate crosses development and test": not set(groups17[dev]) & set(groups17[test]),
        "each duplicate group stays in one development fold": all(len(v) == 1 for v in folds_per_group.values()),
        "five non-empty development folds": len(set(fold.values())) == N_FOLDS,
    }
    files = {
        "dev.csv": _csv_bytes([["row_id"] + header] + [[int(i)] + rows[i] for i in dev]),
        "split_manifest.csv": _csv_bytes([["row_id", "partition", "group_id", "dev_fold"]] + [
            [i, "dev" if i in fold else "test", int(groups[i]), fold.get(i, "")] for i in range(n)]),
        "test_features.csv": _csv_bytes([["row_id"] + header[:-1]] + [[int(i)] + rows[i][:-1] for i in test]),
        "test_labels.csv": _csv_bytes([["row_id", "Revenue"]] + [[int(i), rows[i][-1]] for i in test]),
    }
    info = {"n_rows": n, "n_dev": len(dev), "n_test": len(test), "n_groups": len(ids16),
            "n_dev_positive": int(y[dev].sum()), "checks": {k: bool(v) for k, v in checks.items()},
            "sha256": {name: hashlib.sha256(b).hexdigest() for name, b in files.items()}}
    return files, info


# Keys of data/splits/split_meta.json that hold the recorded hash of each file.
RECORDED_KEYS = {"dev.csv": "dev_csv_sha256", "split_manifest.csv": "manifest_sha256",
                 "test_features.csv": "vault_test_features_sha256", "test_labels.csv": "vault_test_labels_sha256"}
