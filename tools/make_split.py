#!/usr/bin/env python3
"""One-time, deterministic dev/test partition of the raw OSPI CSV (Phase 03). Run by the HUMAN with the encrypted vault mounted.
Writes repo-side: data/development/dev.csv (features+label of DEV rows), data/splits/split_manifest.csv, data/splits/split_meta.json.
Writes vault-side: test_features.csv, test_labels.csv, raw_original/<raw>, vault_meta.json (never agent-readable once unmounted).
Never prints labels, label counts or rows. Refuses to overwrite. See policy/TEST_CUSTODY.md and phases/03/HUMAN_CUSTODY_STEPS.md."""
import csv, sys, os, json, hashlib, argparse, shutil, stat, collections
import numpy as np
import importlib.util as _iu
_sp = _iu.spec_from_file_location("ospi_canon", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ospi_canon.py")); canon = _iu.module_from_spec(_sp); _sp.loader.exec_module(canon)
from sklearn.model_selection import StratifiedGroupKFold
import sklearn
EXPECTED_RAW_SHA256 = "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"
SPLIT_SEED, CV_SEED, TEST_FOLDS, DEV_FOLDS = 42, 42, 5, 5      # fold 0 of a 5-fold stratified-group split = test (20%)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def fail(msg): sys.exit(f"FAIL: {msg}")
def lock(p): os.chmod(p, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--repo", required=True); ap.add_argument("--vault", required=True)
    ap.add_argument("--cleanup-partial", action="store_true", help="remove exactly the files listed in an INCOMPLETE journal (never touches the raw file)")
    ap.add_argument("--synthetic", action="store_true", help="tests only: skip raw-hash and mount checks (refused if the raw file hashes to the registered real dataset)")
    a = ap.parse_args()
    repo, vault, raw = map(os.path.realpath, (a.repo, a.vault, a.raw))
    journal = os.path.join(repo, "data/splits/.split_journal.json")
    if a.cleanup_partial:
        if not os.path.exists(journal): fail("no journal; nothing to clean")
        j = json.load(open(journal))
        if j.get("complete"): fail("journal says complete; refusing to delete a finished split")
        for p in j["created"]:
            try: os.chmod(p, 0o644); os.remove(p); print("removed", os.path.basename(p))
            except OSError: pass
        os.chmod(journal, 0o644); os.remove(journal); print("partial outputs removed; raw file untouched; you may re-run"); return
    if vault == repo or vault.startswith(repo + os.sep): fail("vault must be outside the repository")
    if not a.synthetic and not os.path.ismount(vault): fail("vault path is not a mounted volume")
    rawsha = sha(raw)
    if a.synthetic and rawsha == EXPECTED_RAW_SHA256: fail("--synthetic refused on the real dataset")
    if not a.synthetic and rawsha != EXPECTED_RAW_SHA256: fail("raw CSV hash mismatch")
    out_dev = os.path.join(repo, "data/development/dev.csv"); out_man = os.path.join(repo, "data/splits/split_manifest.csv"); out_meta = os.path.join(repo, "data/splits/split_meta.json")
    v_tf, v_tl, v_raw, v_meta = (os.path.join(vault, x) for x in ("test_features.csv", "test_labels.csv", "raw_original/" + os.path.basename(raw), "vault_meta.json"))
    for p in (out_dev, out_man, out_meta, v_tf, v_tl, v_raw, v_meta):
        if os.path.exists(p): fail(f"output exists (immutable): {os.path.relpath(p, repo) if p.startswith(repo) else os.path.basename(p)}")
    with open(raw, newline="") as f:
        r = csv.reader(f); hdr = next(r); rows = [row for row in r]
    if len(hdr) != 18 or hdr[-1] != "Revenue" or any(len(x) != 18 for x in rows): fail("schema")
    labs = {x[-1] for x in rows}
    if not labs <= {"TRUE", "FALSE"}: fail("label values")
    n = len(rows); feats = hdr[:-1]
    y = np.array([x[-1] == "TRUE" for x in rows], dtype=int)
    if hdr != canon.HEADER: fail("header differs from the expected OSPI header")
    gid = {}; groups = np.empty(n, dtype=int); gid17 = {}; groups17 = np.empty(n, dtype=int)
    for i, x in enumerate(rows):                                    # group = canonical typed 16 predictors (no PageValues): protects BOTH panels
        groups[i] = gid.setdefault(canon.key16(hdr, x), len(gid)); groups17[i] = gid17.setdefault(canon.key17(hdr, x), len(gid17))
    dummy = np.zeros(n)
    # sklearn 1.7.2 StratifiedGroupKFold(shuffle=True) does not balance labels (independent review, Phase 03 stage 1, H1):
    # use a seeded group relabelling + shuffle=False instead; assignment is deterministic and label-balanced.
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(gid)); pg = perm[groups]
    tr, te = next(iter(StratifiedGroupKFold(TEST_FOLDS, shuffle=False).split(dummy, y, pg)))
    dev_idx, test_idx = np.sort(tr), np.sort(te)
    fold = {}
    perm2 = np.random.RandomState(CV_SEED).permutation(len(gid)); pg2 = perm2[groups]
    dsp = StratifiedGroupKFold(DEV_FOLDS, shuffle=False).split(np.zeros(len(dev_idx)), y[dev_idx], pg2[dev_idx])
    for k, (_, v) in enumerate(dsp):
        for j in v: fold[int(dev_idx[j])] = k
    # ---- invariants (print PASS/FAIL only; no label-derived values) ----
    chk = {}
    chk["complete_disjoint"] = set(dev_idx) | set(test_idx) == set(range(n)) and not set(dev_idx) & set(test_idx)
    chk["groups_not_across_partitions"] = not (set(groups[dev_idx]) & set(groups[test_idx]))
    chk["17vector_groups_not_across_partitions"] = not (set(groups17[dev_idx]) & set(groups17[test_idx]))
    chk["test_fraction_19_21pct"] = 0.19 <= len(test_idx) / n <= 0.21
    chk["test_prevalence_matches_global_0.5pp"] = abs(y[test_idx].mean() - y.mean()) <= 0.005
    fg = collections.defaultdict(set)
    for i in dev_idx: fg[int(groups[i])].add(fold[int(i)])
    chk["dev_groups_single_fold"] = all(len(v) == 1 for v in fg.values())
    fg17 = collections.defaultdict(set)
    for i in dev_idx: fg17[int(groups17[i])].add(fold[int(i)])
    chk["dev_17vector_groups_single_fold"] = all(len(v) == 1 for v in fg17.values())
    fp = [y[[i for i in dev_idx if fold[int(i)] == k]].mean() for k in range(DEV_FOLDS)]
    chk["dev_fold_prevalence_within_1pp"] = max(abs(p - y[dev_idx].mean()) for p in fp) <= 0.01
    chk["all_dev_folds_nonempty"] = len(set(fold.values())) == DEV_FOLDS
    for k, v in chk.items(): print(f"check {k}: {'PASS' if v else 'FAIL'}")
    if not all(chk.values()): fail("invariant violated; nothing written")
    # ---- write (any failure removes exactly the files this run created, then exits) ----
    created = []
    def jwrite(complete):
        if os.path.exists(journal): os.chmod(journal, 0o644)
        json.dump({"complete": complete, "created": created, "raw_untouched": True}, open(journal, "w"))
    def tr_open(p, *args, **kw): created.append(p); jwrite(False); return open(p, *args, **kw)
    if os.path.exists(journal): fail("journal exists: a previous run did not finish; use --cleanup-partial after reading the message in HUMAN_CUSTODY_STEPS.md")
    try:
        for p in (out_dev, out_man, out_meta): os.makedirs(os.path.dirname(p), exist_ok=True)
        os.makedirs(os.path.dirname(v_raw), exist_ok=True)
        with tr_open(out_dev, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["row_id"] + hdr)
            for i in dev_idx: w.writerow([int(i)] + rows[i])
        with tr_open(out_man, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["row_id", "partition", "group_id", "dev_fold"])
            for i in range(n):
                isd = i in fold
                w.writerow([i, "dev" if isd else "test", int(groups[i]), fold[i] if isd else ""])
        with tr_open(v_tf, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["row_id"] + feats)
            for i in test_idx: w.writerow([int(i)] + rows[i][:-1])
        with tr_open(v_tl, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["row_id", "Revenue"])
            for i in test_idx: w.writerow([int(i), rows[i][-1]])
        created.append(v_raw); jwrite(False); shutil.copyfile(raw, v_raw)
        if sha(v_raw) != rawsha: fail("vault raw copy hash mismatch")
        meta = {"raw_sha256": rawsha, "n_rows": n, "n_dev": int(len(dev_idx)), "n_test": int(len(test_idx)), "n_groups": len(gid), "n_groups_17vector": len(gid17), "group_key": "canonical typed 16 predictors excluding PageValues (tools/ospi_canon.py)", "ospi_canon_sha256": sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ospi_canon.py")),
                "n_dev_positive": int(y[dev_idx].sum()), "split_seed": SPLIT_SEED, "cv_seed": CV_SEED, "test_fold_rule": "fold 0 of StratifiedGroupKFold(5, shuffle=False) on groups relabelled by RandomState(42).permutation",
                "dev_folds": DEV_FOLDS, "sklearn": sklearn.__version__, "numpy": np.__version__,
                "make_split_sha256": sha(__file__), "dev_csv_sha256": sha(out_dev), "manifest_sha256": sha(out_man),
                "vault_test_features_sha256": sha(v_tf), "vault_test_labels_sha256": sha(v_tl), "vault_raw_copy_sha256": sha(v_raw), "invariants": {k: bool(v) for k, v in chk.items()}}
        json.dump(meta, tr_open(out_meta, "w"), indent=1)
        json.dump({"n_test_positive": int(y[test_idx].sum()), "note": "held-out label count; vault only"}, tr_open(v_meta, "w"))
        for p in (out_dev, out_man, out_meta, v_tf, v_tl, v_raw, v_meta): lock(p)
    except BaseException as e:
        for p in created:
            try: os.chmod(p, 0o644); os.remove(p)
            except OSError: pass
        try: os.remove(journal)
        except OSError: pass
        fail("write phase failed (%s); files created by this run were removed; nothing is half-written" % type(e).__name__)
    jwrite(True); lock(journal)
    print(f"done: n={n} n_dev={len(dev_idx)} n_test={len(test_idx)} n_groups16={len(gid)}; outputs locked read-only")
if __name__ == "__main__": main()
