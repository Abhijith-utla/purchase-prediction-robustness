#!/usr/bin/env python3
"""Verify the partition. Agent stage (no vault): repo-side checks only. Human stage (--vault DIR): also checks vault files against recorded hashes.
Prints PASS/FAIL lines only. Never prints labels, label counts or rows."""
import csv, sys, os, json, hashlib, argparse, collections
import importlib.util as _iu
_sp = _iu.spec_from_file_location("ospi_canon", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ospi_canon.py")); canon = _iu.module_from_spec(_sp); _sp.loader.exec_module(canon)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--vault"); ap.add_argument("--synthetic", action="store_true", help="tests only: skip comparison with the registered official hash"); ap.add_argument("--allow-raw-present", action="store_true", help="pre-removal run: tolerate the plaintext raw file in data/raw"); a = ap.parse_args()
R = os.path.realpath(a.repo); P = lambda x: os.path.join(R, x)
res = {}
meta = None
try:
    meta = json.load(open(P("data/splits/split_meta.json")))
    res["meta_hashes_dev_and_manifest"] = sha(P("data/development/dev.csv")) == meta["dev_csv_sha256"] and sha(P("data/splits/split_manifest.csv")) == meta["manifest_sha256"]
    res["make_split_unchanged"] = sha(P("tools/make_split.py")) == meta["make_split_sha256"]
    man = list(csv.DictReader(open(P("data/splits/split_manifest.csv"))))
    part = {int(m["row_id"]): m["partition"] for m in man}
    res["manifest_complete"] = sorted(part) == list(range(meta["n_rows"]))
    dev = list(csv.reader(open(P("data/development/dev.csv")))); hdr = dev[0]; body = dev[1:]
    ids = [int(x[0]) for x in body]
    res["dev_ids_match_manifest"] = set(ids) == {i for i, p in part.items() if p == "dev"} and len(ids) == meta["n_dev"] == len(set(ids))
    res["n_test_matches"] = sum(1 for p in part.values() if p == "test") == meta["n_test"]
    res["dev_header_expected"] = hdr[1:] == canon.HEADER
    g = {}; ok = True; k17 = collections.defaultdict(set)
    for x in body:
        k = canon.key16(hdr[1:], x[1:]); gi = man[int(x[0])]["group_id"]
        ok &= g.setdefault(k, gi) == gi
        k17[canon.key17(hdr[1:], x[1:])].add(man[int(x[0])]["dev_fold"])
    res["dev_17vector_groups_single_fold"] = all(len(v) == 1 for v in k17.values())
    res["meta_ospi_canon_unchanged"] = sha(P("tools/ospi_canon.py")) == meta["ospi_canon_sha256"]
    jr = json.load(open(P("data/splits/.split_journal.json"))); res["journal_complete"] = jr.get("complete") is True
    res["dev_group_ids_consistent_with_features"] = ok and len(set(g.values())) == len(g)
    gf = collections.defaultdict(set)
    for m in man:
        if m["partition"] == "dev": gf[m["group_id"]].add(m["dev_fold"])
    res["dev_groups_single_fold"] = all(len(v) == 1 for v in gf.values())
    tg = {m["group_id"] for m in man if m["partition"] == "test"}; dg = set(gf)
    res["no_group_in_both_partitions"] = not (tg & dg)
except Exception as e:
    res["exception_" + type(e).__name__] = False
prot = [f for f in os.listdir(P("data/protected")) if f != "README.md"] if os.path.isdir(P("data/protected")) else []
res["data/protected_has_no_files"] = not prot
raw = [f for f in os.listdir(P("data/raw")) if f != "README.md"] if os.path.isdir(P("data/raw")) else []
res["data/raw_has_no_dataset_files"] = (not raw) or a.allow_raw_present
if a.vault and meta is not None:
    V = os.path.realpath(a.vault); m = meta
    res["vault_test_features_hash"] = sha(os.path.join(V, "test_features.csv")) == m["vault_test_features_sha256"]
    res["vault_test_labels_hash"] = sha(os.path.join(V, "test_labels.csv")) == m["vault_test_labels_sha256"]
    REG = "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"      # registered official hash (registers/literature.csv S-UCI-468)
    vraw = os.path.join(V, "raw_original", "online_shoppers_intention.csv")
    res["vault_raw_copy_hash_equals_registered_official_hash"] = (sha(vraw) == m["vault_raw_copy_sha256"] == m["raw_sha256"]) and (a.synthetic or sha(vraw) == REG)
    orig = P("data/raw/online_shoppers_intention.csv")
    if os.path.exists(orig): res["repo_raw_equals_vault_raw_copy"] = sha(orig) == sha(vraw)
    for f in ("data/development/dev.csv", "data/splits/split_manifest.csv", "data/splits/split_meta.json"): res["readonly_" + os.path.basename(f)] = not os.access(P(f), os.W_OK)
    res["vault_test_rows_equal_meta"] = sum(1 for _ in open(os.path.join(V, "test_features.csv"))) - 1 == m["n_test"] == sum(1 for _ in open(os.path.join(V, "test_labels.csv"))) - 1
    tf = open(os.path.join(V, "test_features.csv")).readline().strip().split(",")
    res["vault_test_features_has_no_label_column"] = "Revenue" not in tf
for k, v in res.items(): print(f"{'PASS' if v else 'FAIL'}  {k}")
sys.exit(0 if all(res.values()) else 1)
