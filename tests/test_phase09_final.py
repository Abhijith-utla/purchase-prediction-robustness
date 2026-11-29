"""Phase 09 SYNTHETIC end-to-end validation of the whole final workflow (lock, authorization, prediction runner, masks, commitment, scoring, adversarial cases).
Everything runs on a temporary synthetic tree; the real protected data, vault and labels are never touched."""
import copy, csv, json, os, shutil, subprocess, sys, tempfile, unittest, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tools")); sys.path.insert(0, os.path.join(ROOT, "tests"))
import numpy as np, pandas as pd
from test_phase08_e2e import make_dev
import ospi_final as F, ospi_score as SC, ospi_dev as D, ospi_pipeline as PL
NTEST = 300
def build_world(tmp):
    flat = os.path.join(tmp, "flat"); os.makedirs(flat); make_dev(flat, n=450, seed=0)
    gen = os.path.join(tmp, "gen"); os.makedirs(gen); make_dev(gen, n=NTEST, seed=7); t = pd.read_csv(os.path.join(gen, "dev.csv"), dtype={"Weekend": str, "Revenue": str}); tid = np.arange(900000, 900000 + NTEST); t["row_id"] = tid
    feats = t[["row_id"] + PL.PANELS["FULL"]]; labs = t[["row_id", "Revenue"]]; os.makedirs(os.path.join(tmp, "data/protected"), exist_ok=True)
    feats.to_csv(os.path.join(flat, "test_features_vault.csv"), index=False); labs.to_csv(os.path.join(flat, "test_labels_vault.csv"), index=False)
    sm = pd.read_csv(os.path.join(flat, "split_manifest.csv")); tm = pd.DataFrame({"row_id": tid, "partition": "test", "group_id": 10000 + np.arange(NTEST) // 2, "dev_fold": np.nan}); pd.concat([sm, tm]).to_csv(os.path.join(flat, "split_manifest.csv"), index=False)
    meta = {"raw_sha256": "0" * 64, "dev_csv_sha256": F.sha_file(os.path.join(flat, "dev.csv")), "manifest_sha256": F.sha_file(os.path.join(flat, "split_manifest.csv")), "vault_test_features_sha256": F.sha_file(os.path.join(flat, "test_features_vault.csv")), "vault_test_labels_sha256": F.sha_file(os.path.join(flat, "test_labels_vault.csv")), "n_dev": 450, "n_test": NTEST}
    json.dump(meta, open(os.path.join(flat, "split_meta.json"), "w")); return flat
def make_code_root(tmp):
    cr = os.path.join(tmp, "code")
    for d in ("src", "tools", "configs"): shutil.copytree(os.path.join(ROOT, d), os.path.join(cr, d), ignore=shutil.ignore_patterns("__pycache__"))
    for f in F.DOC_FILES:
        if os.path.exists(os.path.join(ROOT, f)): os.makedirs(os.path.dirname(os.path.join(cr, f)), exist_ok=True); shutil.copy(os.path.join(ROOT, f), os.path.join(cr, f))
    return cr
class Mut:
    """Temporarily replace a file's bytes and restore it."""
    def __init__(self, path, fn): self.p, self.fn = path, fn
    def __enter__(self): self.b = open(self.p, "rb").read(); open(self.p, "wb").write(self.fn(self.b)); return self
    def __exit__(self, *a): open(self.p, "wb").write(self.b)
class TFinal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore"); cls.tmp = tempfile.mkdtemp(); cls.flat = build_world(cls.tmp); os.environ["OSPI_DEV_DIR"] = cls.flat; os.environ["OSPI_OUT_ROOT"] = cls.tmp; D._D.clear()
        import run_phase08 as RP
        for st in ("sel", "selcfg", "nested", "final"): s = RP.main(["--stage", st, "--limit-configs", "2", "--workers", "3", "--profile", "nested_npv_only"]); assert all(not v["status"].get("FAILED") and not v["status"].get("BLOCKED") for v in s.values()), s
        cls.code = make_code_root(cls.tmp); os.makedirs(os.path.join(cls.code, "phases/09"), exist_ok=True)
        cls.cfg = F.Cfg(root=cls.tmp, code_root=cls.code, split_meta=os.path.join(cls.flat, "split_meta.json"), split_manifest=os.path.join(cls.flat, "split_manifest.csv"), dev_csv=os.path.join(cls.flat, "dev.csv"), features=os.path.join(cls.tmp, "data/protected/test_features.csv"), synthetic=True)
        cls.lock = F.build_lock(cls.cfg); cls.labels = os.path.join(cls.flat, "test_labels_vault.csv")
        subprocess.run(["git", "init", "-q"], cwd=cls.tmp); subprocess.run(["git", "config", "user.email", "t@t"], cwd=cls.tmp); subprocess.run(["git", "config", "user.name", "t"], cwd=cls.tmp)
    @classmethod
    def tearDownClass(cls):
        for k in ("OSPI_DEV_DIR", "OSPI_OUT_ROOT"): os.environ.pop(k, None)
        shutil.rmtree(cls.tmp, ignore_errors=True)
    def export_features(self): shutil.copy(os.path.join(self.flat, "test_features_vault.csv"), self.cfg.features)
    def authorize(self, sha=None): json.dump({"lock_sha256": sha or self.lock["lock_sha256"], "authorized_by": "human custodian", "scope": "predictions batch"}, open(self.cfg.auth, "w"))
    # ---- order matters: tests are numbered so the shared fixture progresses lock -> predictions -> scoring
    def test_01_lock_is_valid_and_complete(self):
        self.assertEqual(F.verify_lock(self.cfg), []); self.assertEqual(len(self.lock["fitted_pipelines"]), 18); self.assertEqual(self.lock["final_prediction_manifest"]["n_rows"], 1440); self.assertEqual(self.lock["thresholds"]["NPV|dummy"]["threshold"], 0.0)
        self.assertEqual(len(self.lock["orientation"]["pairs"]), 3); self.assertEqual(self.lock["analysis"]["B"], 5000); self.assertEqual(self.lock["analysis"]["margins"]["delta_eq_pairwise_AP"], 0.02)
    def test_02_lock_detects_changes(self):
        c = self.cfg; ff = os.path.join(c.root, self.lock["fitted_pipelines"]["FITF.NPV.rf.base"]["path"])
        with Mut(ff, lambda b: b[:-1] + bytes([b[-1] ^ 1])): self.assertTrue(any("fitted pipeline" in e for e in F.verify_lock(c)))                                       # changed model file
        with Mut(os.path.join(c.code_root, "configs/phase06_statistics.json"), lambda b: b + b" "): self.assertTrue(any("configs file changed" in e for e in F.verify_lock(c)))     # changed configuration
        with Mut(os.path.join(c.code_root, "src/ospi_stats.py"), lambda b: b + b"\n#x"): self.assertTrue(any("code file changed" in e for e in F.verify_lock(c)))              # changed code
        with Mut(c.lock, lambda b: b.replace(b'"B": 5000', b'"B": 4000')): self.assertTrue(any("lock content" in e for e in F.verify_lock(c)))                                    # edited lock
        with Mut(c.split_meta, lambda b: b.replace(b'"n_test": 300', b'"n_test": 301') if False else json.dumps({**json.loads(b), "vault_test_labels_sha256": "1" * 64}).encode()): self.assertTrue(any("split metadata" in e for e in F.verify_lock(c)))
        with Mut(c.dev_ledger, lambda b: b + b"\n"): self.assertTrue(any("ledger" in e for e in F.verify_lock(c)))
        with Mut(c.fin_manifest, lambda b: b.replace(b"FIN.NPV.rf.base.clean", b"FIN.NPV.rf.base.cleax")): self.assertTrue(any("final prediction manifest" in e for e in F.verify_lock(c)))
    def test_03_runner_requires_authorization_and_valid_features(self):
        c = self.cfg; self.export_features()
        with self.assertRaises(RuntimeError) as cm: F.run_predictions(c)
        self.assertIn("authorization", str(cm.exception)); self.authorize("f" * 64)
        with self.assertRaises(RuntimeError) as cm: F.run_predictions(c)
        self.assertIn("different lock", str(cm.exception)); self.authorize()
        df = pd.read_csv(c.features, dtype={"Weekend": str}); tmp = c.features
        for name, mut in (("hash", lambda d: d.assign(ExitRates=d.ExitRates + 1e-9)), ("label_column", lambda d: d.assign(Revenue="TRUE")), ("shuffled", lambda d: d.sample(frac=1, random_state=1)), ("missing_rows", lambda d: d.iloc[:-1])):
            mut(df).to_csv(tmp, index=False)
            with self.assertRaises(RuntimeError, msg=name): F.load_features(c, self.lock)
        self.export_features(); F.load_features(c, self.lock)
    def test_04_prediction_batch_masks_and_commitment(self):
        c = self.cfg; self.export_features(); self.authorize(); com = F.run_predictions(c, log=lambda *a: None)
        self.assertEqual(com["n_predictions"], 1440); self.assertFalse(com["labels_accessed"]); self.assertFalse(com["metrics_computed"]); self.assertEqual(F.completeness_final(c), []); self.assertEqual(F.verify_commitment(c, com["commitment_sha256"], check_git=False), [])
        mr = D.load_json(os.path.join(c.pred_dir, "masks", "MASK_RECORDS.json")); r = mr["NPV|rand:0.20:s03"]; self.assertEqual(set(r["masked_per_column"].values()), {int(np.floor(0.2 * NTEST + 0.5))}); self.assertEqual(r["n_rows"], NTEST); self.assertEqual(r["eligible_cells"], NTEST * 8)
        self.assertEqual(mr["FULL|group:pagevalues"]["masked_cells"], NTEST); self.assertNotIn("NPV|group:pagevalues", mr)
        z = D.load_npz(os.path.join(c.pred_dir, "masks", "NPV__rand_0.20_s03.npz")); zf = D.load_npz(os.path.join(c.pred_dir, "masks", "FULL__rand_0.20_s03.npz")); m1 = np.unpackbits(z["mask"])[:NTEST * 8].reshape(NTEST, 8); m2 = np.unpackbits(zf["mask"])[:NTEST * 9].reshape(NTEST, 9)
        self.assertTrue(np.array_equal(m1, m2[:, :8]))                                                                      # shared features carry identical masks across panels
        a = D.load_npz(os.path.join(c.root, "results/final_predictions/FIN.NPV.rf.base.rand_0.20_s03.npz")); b = D.load_npz(os.path.join(c.root, "results/final_predictions/FIN.NPV.lr.base.rand_0.20_s03.npz")); self.assertTrue(np.array_equal(a["row_id"], b["row_id"]))
        src = open(os.path.join(ROOT, "src/ospi_final.py")).read(); self.assertNotIn("test_labels.csv", src); self.assertNotIn("Revenue", src); self.assertNotIn("labels_path", src)                    # the prediction code never names the labels
        s1 = F.fin_rows(c); self.assertEqual(len({r["exp_id"] for r in s1}), 1440)
        mt = {p: os.path.getmtime(p) for p in [c.commitment] + [os.path.join(c.pred_dir, "masks", f) for f in os.listdir(os.path.join(c.pred_dir, "masks"))]}; again = F.run_predictions(c, log=lambda *a: None); self.assertEqual(again["commitment_sha256"], com["commitment_sha256"]); self.assertEqual(mt, {p: os.path.getmtime(p) for p in mt})                       # nothing rewritten after the commitment                                          # resumable and deterministic
        self.__class__.com = com
    def test_05_commitment_adversarial(self):
        c = self.cfg; com = self.com; sha = com["commitment_sha256"]; p = os.path.join(c.root, "results/final_predictions/FIN.NPV.xgb.base.clean.npz")
        with Mut(p, lambda b: b[:-8] + bytes(8)): self.assertTrue(any("altered after commitment" in e for e in F.verify_commitment(c, sha, False)))                       # altered predictions
        z = D.load_npz(p); sh = {"row_id": z["row_id"][::-1].copy(), "score": z["score"][::-1].copy()}                                                              # shuffled row ids
        with Mut(p, lambda b: (D.save_npz(p + ".t", **sh), open(p + ".t", "rb").read())[1]): self.assertTrue(any("altered" in e for e in F.verify_commitment(c, sha, False)))
        os.remove(p + ".t")
        self.assertTrue(any("custodian" in e for e in F.verify_commitment(c, "0" * 64, False)))                                                                           # wrong commitment hash
        b = open(p, "rb").read(); os.remove(p); self.assertTrue(any("missing" in e.lower() for e in F.verify_commitment(c, sha, False)))                                  # missing condition
        open(p, "wb").write(b)
        dup = os.path.join(c.root, "results/final_predictions/FIN.NPV.xgb.base.clean_copy.npz"); shutil.copy(p, dup); self.assertTrue(any("UNEXPECTED" in e for e in F.verify_commitment(c, sha, False))); os.remove(dup)                 # duplicate artifact
        led = open(c.pred_ledger).read()
        try:
            e = json.loads(open(c.pred_ledger).read().splitlines()[0]); e2 = dict(e, artifact_sha256="0" * 64); open(c.pred_ledger, "a").write(json.dumps(e2) + "\n"); self.assertTrue(F.completeness_final(c))                        # duplicate/conflicting ledger entry
        finally: open(c.pred_ledger, "w").write(led)
        with Mut(c.commitment, lambda b: b.replace(b'"n_predictions": 1440', b'"n_predictions": 1439')): self.assertTrue(any("altered" in e for e in F.verify_commitment(c, sha, False)))
        self.assertEqual(F.verify_commitment(c, sha, False), [])
    def test_06_git_checkpoint_required(self):
        c = self.cfg; sha = self.com["commitment_sha256"]; self.assertTrue(any("not checked in" in e for e in F.verify_commitment(c, sha, True)))
        subprocess.run(["git", "add", "results/final_predictions", "results/ledger/final_predictions.jsonl"], cwd=c.root, check=True); subprocess.run(["git", "commit", "-qm", "commitment"], cwd=c.root, check=True); self.assertEqual(F.verify_commitment(c, sha, True), [])
        with open(c.pred_ledger, "a") as f: f.write("\n")
        self.assertTrue(any("uncommitted" in e for e in F.verify_commitment(c, sha, True)))
        subprocess.run(["git", "checkout", "--", "results/ledger/final_predictions.jsonl"], cwd=c.root, check=True)
    def test_065_lock_amendment_is_limited_to_scorer_tooling(self):
        c = self.cfg; sha = self.com["commitment_sha256"]; sp = os.path.join(c.code_root, "src/ospi_score.py"); st = os.path.join(c.code_root, "src/ospi_stats.py"); b = open(sp, "rb").read(); b2 = open(st, "rb").read(); lk = open(c.lock, "rb").read()
        try:
            self.assertTrue(any("lock" in e for e in F.verify_commitment(c, sha, False)) is False)
            open(st, "ab").write(b"\n# not allowed")
            with self.assertRaises(RuntimeError): F.amend_lock(c, "tooling fix")                                                                   # a change outside the scorer files is refused
            self.assertEqual(open(c.lock, "rb").read(), lk); open(st, "wb").write(b2)
            an = os.path.join(c.code_root, "src/ospi_analysis.py"); b3 = open(an, "rb").read(); open(an, "ab").write(b"\n# changing a registered calculation")
            try:
                with self.assertRaises(RuntimeError) as cm: F.amend_lock(c, "change the statistics")                                                 # registered calculations cannot be amended after the commitment
                self.assertIn("ospi_analysis", str(cm.exception))
            finally: open(an, "wb").write(b3)
            open(sp, "ab").write(b"\n# scorer I/O fix")
            a = F.amend_lock(c, "scorer I/O fix"); self.assertEqual(a["changed_code_files"], ["src/ospi_score.py"]); self.assertEqual(F.verify_lock(c), []); self.assertEqual(F.verify_commitment(c, sha, False), [])
            with self.assertRaises(RuntimeError): F.amend_lock(c, "")
        finally:
            open(st, "wb").write(b2)
    def test_066_mask_files_are_verified(self):
        c = self.cfg; sha = self.com["commitment_sha256"]; mp = os.path.join(c.pred_dir, "masks", "NPV__rand_0.20_s03.npz")
        with Mut(mp, lambda b: b[:-1] + bytes([b[-1] ^ 1])): self.assertTrue(any("mask file altered" in e for e in F.verify_commitment(c, sha, False)))
        x = os.path.join(c.pred_dir, "masks", "stray.npz"); open(x, "wb").write(b"x"); self.assertTrue(any("UNEXPECTED mask" in e for e in F.verify_commitment(c, sha, False))); os.remove(x)
    def test_07_label_alignment_and_hash_checks(self):
        ids = np.arange(900000, 900000 + NTEST); lab = pd.read_csv(self.labels, dtype=str); exp = (lab.set_index("row_id").loc[ids.astype(str), "Revenue"] == "TRUE").astype(int).values if False else (lab.assign(row_id=lab.row_id.astype(int)).set_index("row_id").loc[ids, "Revenue"] == "TRUE").astype(int).values
        stub = lambda p: {"dataset": {"vault_test_labels_sha256": F.sha_file(p)}}; d = tempfile.mkdtemp()
        sh = os.path.join(d, "shuf.csv"); lab.sample(frac=1, random_state=3).to_csv(sh, index=False); self.assertTrue(np.array_equal(SC.read_labels(sh, stub(sh), ids), exp))                    # row order in the file is irrelevant: alignment is by row id
        for name, df in (("dup", pd.concat([lab, lab.iloc[:1]])), ("missing", lab.iloc[:-1]), ("unexpected", lab.assign(row_id=lab.row_id.astype(int) + 1)), ("bad_value", lab.assign(Revenue="YES"))):
            q = os.path.join(d, name + ".csv"); df.to_csv(q, index=False)
            with self.assertRaises(RuntimeError, msg=name): SC.read_labels(q, stub(q), ids)
        with self.assertRaises(RuntimeError): SC.read_labels(self.labels, {"dataset": {"vault_test_labels_sha256": "0" * 64}}, ids)                                                  # incorrect label hash
        P = SC.load_predictions(self.cfg, ids); self.assertEqual(len(P), 1440)
        p = os.path.join(self.cfg.root, "results/final_predictions/FIN.NPV.lr.base.clean.npz"); z = D.load_npz(p)
        with Mut(p, lambda b: (D.save_npz(p + ".t", row_id=z["row_id"][::-1].copy(), score=z["score"]), open(p + ".t", "rb").read())[1]):
            with self.assertRaises(RuntimeError): SC.load_predictions(self.cfg, ids)                                                                                                   # shuffled/misaligned ids
        os.remove(p + ".t")
    def test_08_scoring_end_to_end_and_post_reveal_locks(self):
        c = self.cfg; sha = self.com["commitment_sha256"]
        with self.assertRaises(RuntimeError) as cm: SC.run_scoring(c, self.labels, "0" * 64, check_git=True)
        self.assertFalse(os.path.exists(os.path.join(c.scores_dir, "REVEAL_STARTED.json")))                                              # refused before any label contact
        bad = os.path.join(self.flat, "bad_labels.csv"); shutil.copy(self.labels, bad); open(bad, "a").write("1,TRUE\n")
        with self.assertRaises(RuntimeError): SC.run_scoring(c, bad, sha, check_git=True)
        self.assertFalse(os.path.exists(os.path.join(c.scores_dir, "REVEAL_STARTED.json")))                                              # wrong label hash: nothing read
        out = SC.run_scoring(c, self.labels, sha, check_git=True, log=lambda *a: None)
        for f in ("final_results.json", "final_results_tables.md", "REVEAL_RECORD.json", "REVEAL_STARTED.json", "attempts.jsonl"): self.assertTrue(os.path.exists(os.path.join(c.scores_dir, f)), f)
        self.assertEqual(out["B"], 5000); self.assertEqual(len(out["H1"]["cells"]), 12); self.assertEqual(out["H3c"]["n_intervals"], 45); self.assertEqual(len(out["H3c"]["cells"]), 15); self.assertIn("npv_lo", next(iter(out["H3c"]["cells"].values()))); self.assertEqual(len(out["H2"]["cells"]), 12)
        self.assertEqual(out["H1"]["n_valid_replicates"], {"A": 5000, "B": 5000, "C": 5000}); self.assertIn(out["H1"]["verdict"]["status"], {"falsified", "contradictory", "inconclusive", "supported", "supported_direction_only", "not_supported"}); self.assertIn("scope", out["H1"]["verdict"])
        from sklearn.metrics import average_precision_score
        lab = pd.read_csv(self.labels, dtype=str); y = (lab.set_index("row_id").loc[np.arange(900000, 900000 + NTEST), "Revenue"] == "TRUE").astype(int).values if False else (lab.assign(row_id=lab.row_id.astype(int)).set_index("row_id").loc[np.arange(900000, 900000 + NTEST), "Revenue"] == "TRUE").astype(int).values
        z = D.load_npz(os.path.join(c.root, "results/final_predictions/FIN.FULL.rf.base.clean.npz")); self.assertAlmostEqual(out["ap"]["FULL|rf|clean"]["hat"], average_precision_score(y, z["score"]), places=12)      # independent recomputation
        self.assertAlmostEqual(out["ap"]["NPV|dummy|clean"]["hat"], y.mean(), places=12); self.assertAlmostEqual(out["prevalence"], y.mean(), places=12)
        for k in ("balanced_accuracy", "accuracy", "precision_undefined", "roc_auc", "f1", "precision", "recall"): self.assertIn(k, out["secondary_metrics_at_frozen_threshold"]["NPV|rf|clean"])
        d = out["random_masking_diagnostics"]["NPV|rf|rand:0.20"]; self.assertTrue({"two_way_ci95", "session_only_ci95", "mask_only_ci95"} <= set(d)); self.assertIn("H1_D|rf>lr|rand:0.20" if "H1_D|rf>lr|rand:0.20" in out["random_masking_diagnostics"] else next(k for k in out["random_masking_diagnostics"] if k.startswith("H1_D")), out["random_masking_diagnostics"])
        self.assertIn("retained_fraction", out["degradation"]["NPV|rf|rand:0.20"]); self.assertIn("n_valid_replicates", out["H3a"]); self.assertIn("n_valid_replicates", out["H3b"]); self.assertIn("n_valid_replicates", out["H2"]); self.assertIn("validity_flags", out)
        self.assertEqual(D.load_json(os.path.join(c.scores_dir, "REVEAL_STARTED.json"))["lock_sha256"], F.lock_sha(c)); self.assertEqual(D.load_json(os.path.join(c.scores_dir, "REVEAL_RECORD.json"))["lock_sha256"], F.lock_sha(c))
        txt = open(os.path.join(c.scores_dir, "final_results_tables.md")).read(); self.assertIn("H1 (confirmatory)", txt); self.assertIn("H3c", txt); self.assertIn("Error analysis", txt)
        for root, _, files in os.walk(c.scores_dir):                                                                                      # no label-bearing output
            for f in files:
                t = open(os.path.join(root, f), errors="ignore").read(); self.assertNotIn("Revenue", t); self.assertFalse(t.startswith("row_id"))
        with self.assertRaises(RuntimeError) as cm: SC.run_scoring(c, self.labels, sha, check_git=True)
        self.assertIn("already completed", str(cm.exception))
        os.remove(c.pred_ledger); os.makedirs(os.path.dirname(c.pred_ledger), exist_ok=True)
        with self.assertRaises(RuntimeError): F.run_predictions(c)                                                                         # no new predictions after the reveal marker
class TUnits(unittest.TestCase):
    def test_h1_registered_grid_is_enforced_in_scorer_path(self):
        import ospi_stats as S
        with self.assertRaises(ValueError): S.h1_verdict({(0, 0): "persisted_meaningful"})
if __name__ == "__main__": unittest.main(verbosity=2)
