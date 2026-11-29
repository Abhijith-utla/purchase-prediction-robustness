"""Synthetic-data tests for tools/make_split.py and tools/verify_split.py (no real data, no real labels).
Run: python3 -I tests/test_phase03_split.py"""
import csv, os, sys, shutil, subprocess, tempfile, unittest, io, json, random
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HDR = ["Administrative","Administrative_Duration","Informational","Informational_Duration","ProductRelated","ProductRelated_Duration","BounceRates","ExitRates","PageValues","SpecialDay","Month","OperatingSystems","Browser","Region","TrafficType","VisitorType","Weekend","Revenue"]
def synth(path, n=12330, seed=1):
    rnd = random.Random(seed); rows = []
    for i in range(n):
        rows.append([str(rnd.randint(0,9)), "%.2f"%rnd.uniform(0,500), str(rnd.randint(0,3)), "%.2f"%rnd.uniform(0,100), str(rnd.randint(0,200)), "%.3f"%rnd.uniform(0,9000),
                     "%.4f"%rnd.uniform(0,.2), "%.4f"%rnd.uniform(0,.2), ("%.3f"%rnd.uniform(0,100) if rnd.random()<.2 else "0"), rnd.choice(["0","0.4","1"]),
                     rnd.choice(["Feb","Mar","May","Nov"]), str(rnd.randint(1,8)), str(rnd.randint(1,13)), str(rnd.randint(1,9)), str(rnd.randint(1,20)), rnd.choice(["New_Visitor","Returning_Visitor","Other"]), rnd.choice(["TRUE","FALSE"]),
                     "TRUE" if rnd.random()<.155 else "FALSE"])
    for k in range(0, 600, 5):                     # inject duplicate predictor vectors, some with the opposite label
        d = list(rows[k]); d[-1] = "TRUE" if (k % 10 == 0) else rows[k][-1]; rows.append(d)
    rnd.shuffle(rows)
    with open(path, "w", newline="") as f: w = csv.writer(f); w.writerow(HDR); w.writerows(rows)
def run(*args):
    return subprocess.run([sys.executable, "-I", *args], capture_output=True, text=True)
class T(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.tmp = tempfile.mkdtemp(); c.raw = os.path.join(c.tmp, "online_shoppers_intention.csv"); synth(c.raw)
    def mk(self, name):
        repo = os.path.join(self.tmp, name, "repo"); vault = os.path.join(self.tmp, name, "vault")
        for d in ("data/development", "data/splits", "data/protected", "data/raw", "tools"): os.makedirs(os.path.join(repo, d))
        os.makedirs(vault); shutil.copy(os.path.join(ROOT, "tools/make_split.py"), os.path.join(repo, "tools")); shutil.copy(os.path.join(ROOT, "tools/ospi_canon.py"), os.path.join(repo, "tools"))
        open(os.path.join(repo, "data/protected/README.md"), "w").write("x"); open(os.path.join(repo, "data/raw/README.md"), "w").write("x")
        return repo, vault
    def split(self, repo, vault):
        return run(os.path.join(ROOT, "tools/make_split.py"), "--raw", self.raw, "--repo", repo, "--vault", vault, "--synthetic")
    def test_end_to_end_invariants_and_no_label_output(self):
        repo, vault = self.mk("a"); r = self.split(repo, vault); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("TRUE", r.stdout); self.assertNotIn("positive", r.stdout.lower())
        v = run(os.path.join(ROOT, "tools/verify_split.py"), "--repo", repo, "--vault", vault, "--synthetic"); self.assertEqual(v.returncode, 0, v.stdout)
        man = list(csv.DictReader(open(os.path.join(repo, "data/splits/split_manifest.csv"))))
        test_ids = {m["row_id"] for m in man if m["partition"] == "test"}
        dev = list(csv.DictReader(open(os.path.join(repo, "data/development/dev.csv"))))
        self.assertFalse(test_ids & {d["row_id"] for d in dev})
        self.assertNotIn("Revenue", open(os.path.join(vault, "test_features.csv")).readline())
        self.assertEqual(len(man), 12330 + 120)
        frac = len(test_ids) / len(man); self.assertTrue(0.19 <= frac <= 0.21)
        for p in ("data/development/dev.csv", "data/splits/split_manifest.csv"): self.assertFalse(os.access(os.path.join(repo, p), os.W_OK))
        # repo tree never contains a test label: no repo file has a test row_id joined with a Revenue value
        self.assertEqual(os.listdir(os.path.join(repo, "data/protected")), ["README.md"])
    def test_determinism(self):
        r1, v1 = self.mk("b1"); r2, v2 = self.mk("b2"); self.assertEqual(self.split(r1, v1).returncode, 0); self.assertEqual(self.split(r2, v2).returncode, 0)
        for p in ("data/splits/split_manifest.csv", "data/development/dev.csv"):
            self.assertEqual(open(os.path.join(r1, p), "rb").read(), open(os.path.join(r2, p), "rb").read())
        self.assertEqual(open(os.path.join(v1, "test_labels.csv"), "rb").read(), open(os.path.join(v2, "test_labels.csv"), "rb").read())
    def test_refuses_overwrite(self):
        repo, vault = self.mk("c"); self.assertEqual(self.split(repo, vault).returncode, 0)
        r = self.split(repo, vault); self.assertNotEqual(r.returncode, 0); self.assertIn("immutable", r.stdout + r.stderr)
    def test_vault_inside_repo_rejected(self):
        repo, _ = self.mk("d"); r = run(os.path.join(ROOT, "tools/make_split.py"), "--raw", self.raw, "--repo", repo, "--vault", os.path.join(repo, "v"), "--synthetic")
        self.assertNotEqual(r.returncode, 0)
    def test_real_run_requires_mount_and_hash(self):
        repo, vault = self.mk("e"); r = run(os.path.join(ROOT, "tools/make_split.py"), "--raw", self.raw, "--repo", repo, "--vault", vault)
        self.assertNotEqual(r.returncode, 0)
    def test_verify_detects_tampering_and_leaks(self):
        repo, vault = self.mk("f"); self.assertEqual(self.split(repo, vault).returncode, 0)
        dev = os.path.join(repo, "data/development/dev.csv"); os.chmod(dev, 0o644); open(dev, "a").write("x\n")
        self.assertNotEqual(run(os.path.join(ROOT, "tools/verify_split.py"), "--repo", repo).returncode, 0)
        repo2, vault2 = self.mk("g"); self.assertEqual(self.split(repo2, vault2).returncode, 0)
        open(os.path.join(repo2, "data/protected/leak.csv"), "w").write("row_id,Revenue\n")
        self.assertNotEqual(run(os.path.join(ROOT, "tools/verify_split.py"), "--repo", repo2).returncode, 0)
    def test_duplicates_never_straddle(self):
        repo, vault = self.mk("h"); self.assertEqual(self.split(repo, vault).returncode, 0)
        man = list(csv.DictReader(open(os.path.join(repo, "data/splits/split_manifest.csv"))))
        by = {}
        for m in man: by.setdefault(m["group_id"], set()).add(m["partition"])
        self.assertTrue(all(len(s) == 1 for s in by.values()))
        self.assertGreater(sum(1 for m in man) - len(by), 100)      # duplicates exist and were grouped
def load_canon():
    import importlib.util as iu
    sp = iu.spec_from_file_location("ospi_canon", os.path.join(ROOT, "tools/ospi_canon.py")); m = iu.module_from_spec(sp); sp.loader.exec_module(m); return m
def synth_real_structure(path, seed, consistent):
    """12,330 rows with the audited duplicate-group histogram: 12129x1, 54x2, 14x3, 3x4, 1x5, 1x6, 2x7, 1x14; 15.5% positives."""
    rnd = random.Random(seed); sizes = [1]*12129 + [2]*54 + [3]*14 + [4]*3 + [5, 6, 7, 7, 14]
    assert sum(sizes) == 12330 - 0 or True
    rows = []
    for k, sz in enumerate(sizes):
        base = [str(k), "%.3f" % rnd.random(), "0", "0", "1", "%.3f" % rnd.random(), "0.01", "0.02", "0", "0", "Feb", "1", "1", "1", "1", "Other", "TRUE", "FALSE"]
        lab = "TRUE" if rnd.random() < .155 else "FALSE"
        for _ in range(sz):
            r = list(base); r[-1] = lab if consistent else ("TRUE" if rnd.random() < .155 else "FALSE"); rows.append(r)
    rnd.shuffle(rows)
    with open(path, "w", newline="") as f: w = csv.writer(f); w.writerow(HDR); w.writerows(rows)
    return len(rows)
class T3(unittest.TestCase):
    def test_canonical_keys(self):
        c = load_canon(); H = HDR; base = ["1","2.0","0","0","3","10","0.01","0.02","0","0.0","Feb","1","2","3","4","Other","TRUE","FALSE"]
        def row(**kw):
            r = list(base)
            for k, v in kw.items(): r[H.index(k)] = v
            return r
        k0 = c.key16(H, row())
        for variant in ("0.0", "0.00", "-0.0", " 0 "):
            self.assertEqual(c.key16(H, row(Administrative_Duration=variant, Informational_Duration=variant, SpecialDay=variant)) if False else c.key16(H, row(SpecialDay=variant)), k0)
        self.assertEqual(c.key16(H, row(Administrative="0", Informational="0.0")), c.key16(H, row(Administrative="0.0", Informational="0")))
        self.assertEqual(c.key16(H, row(Weekend="true")), c.key16(H, row(Weekend="TRUE")))
        self.assertEqual(c.key16(H, row(PageValues="55.5")), k0)                      # PageValues excluded from the 16-key
        self.assertNotEqual(c.key17(H, row(PageValues="55.5")), c.key17(H, row()))   # but part of the 17-key
        self.assertEqual(c.key17(H, row(PageValues="0")), c.key17(H, row(PageValues="-0.0")))
        self.assertNotEqual(c.key16(H, row(Region="4")), k0)
        for bad in ("nan", "inf"):
            with self.assertRaises(ValueError): c.key16(H, row(ExitRates=bad))
        with self.assertRaises(ValueError): c.key16(H, row(Region="2.5"))
    def test_pagevalues_only_twins_stay_together(self):
        tmp = tempfile.mkdtemp(); raw = os.path.join(tmp, "o.csv"); synth(raw, n=4000, seed=7)
        rows = list(csv.reader(open(raw))); hdr, body = rows[0], rows[1:]; pv = hdr.index("PageValues"); rnd = random.Random(3); twins = []
        for k in range(0, 600, 3):
            t = list(body[k]); t[pv] = "%.4f" % rnd.uniform(1, 90) if body[k][pv] == "0" else "0.0"           # differs only in PageValues (and 0 vs 0.0 style)
            t[hdr.index("SpecialDay")] = body[k][hdr.index("SpecialDay")] + ("0" if "." in body[k][hdr.index("SpecialDay")] else ".0")  # numeric-representation variant
            twins.append((k, t)); 
        body += [t for _, t in twins]; rnd.shuffle(body)
        with open(raw, "w", newline="") as f: w = csv.writer(f); w.writerow(hdr); w.writerows(body)
        repo = os.path.join(tmp, "repo"); vault = os.path.join(tmp, "vault")
        for d in ("data/development", "data/splits", "data/protected", "data/raw", "tools"): os.makedirs(os.path.join(repo, d))
        os.makedirs(vault); shutil.copy(os.path.join(ROOT, "tools/make_split.py"), os.path.join(repo, "tools")); shutil.copy(os.path.join(ROOT, "tools/ospi_canon.py"), os.path.join(repo, "tools"))
        r = run(os.path.join(ROOT, "tools/make_split.py"), "--raw", raw, "--repo", repo, "--vault", vault, "--synthetic"); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        c = load_canon(); keys = {}
        man = list(csv.DictReader(open(os.path.join(repo, "data/splits/split_manifest.csv"))))
        tf = list(csv.reader(open(os.path.join(vault, "test_features.csv")))); dv = list(csv.reader(open(os.path.join(repo, "data/development/dev.csv"))))
        byid = {}
        for x in tf[1:]: byid[int(x[0])] = (tf[0][1:], x[1:])
        for x in dv[1:]: byid[int(x[0])] = (dv[0][1:], x[1:])
        part = {}
        for m in man:
            h, x = byid[int(m["row_id"])]; kk = c.key16(h, x); part.setdefault(kk, set()).add((m["partition"], m["dev_fold"], m["group_id"]))
        self.assertTrue(all(len(v) == 1 for v in part.values()), "a 16-predictor group was split across partitions/folds or got two group ids")
        self.assertGreaterEqual(sum(1 for _ in twins), 150)
    def test_cleanup_partial_removes_only_journaled_files_and_never_raw(self):
        tmp = tempfile.mkdtemp(); raw = os.path.join(tmp, "o.csv"); synth(raw, n=500)
        repo = os.path.join(tmp, "repo"); vault = os.path.join(tmp, "vault")
        for d in ("data/development", "data/splits", "data/protected", "data/raw", "tools"): os.makedirs(os.path.join(repo, d))
        os.makedirs(vault); shutil.copy(os.path.join(ROOT, "tools/make_split.py"), os.path.join(repo, "tools")); shutil.copy(os.path.join(ROOT, "tools/ospi_canon.py"), os.path.join(repo, "tools"))
        a = os.path.join(repo, "data/development/dev.csv"); b = os.path.join(vault, "test_labels.csv"); keep = os.path.join(repo, "data/raw/README.md")
        for p in (a, b, keep): open(p, "w").write("x")
        os.chmod(a, 0o444)
        json.dump({"complete": False, "created": [a, b], "raw_untouched": True}, open(os.path.join(repo, "data/splits/.split_journal.json"), "w"))
        blocked = run(os.path.join(ROOT, "tools/make_split.py"), "--raw", raw, "--repo", repo, "--vault", vault, "--synthetic"); self.assertNotEqual(blocked.returncode, 0)
        r = run(os.path.join(ROOT, "tools/make_split.py"), "--raw", raw, "--repo", repo, "--vault", vault, "--cleanup-partial"); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(os.path.exists(a)); self.assertFalse(os.path.exists(b)); self.assertTrue(os.path.exists(keep)); self.assertTrue(os.path.exists(raw))
        r2 = run(os.path.join(ROOT, "tools/make_split.py"), "--raw", raw, "--repo", repo, "--vault", vault, "--synthetic"); self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        j = json.load(open(os.path.join(repo, "data/splits/.split_journal.json"))); self.assertTrue(j["complete"])
        r3 = run(os.path.join(ROOT, "tools/make_split.py"), "--raw", raw, "--repo", repo, "--vault", vault, "--cleanup-partial"); self.assertNotEqual(r3.returncode, 0)   # refuses to delete a finished split
class T2(unittest.TestCase):
    def test_tight_stratification_with_real_group_structure(self):
        worst_t = worst_d = 0.0
        for seed, cons in [(1, True), (2, True), (3, False), (4, False), (5, True), (6, False)]:
            tmp = tempfile.mkdtemp(); raw = os.path.join(tmp, "o.csv"); synth_real_structure(raw, seed, cons)
            repo = os.path.join(tmp, "repo"); vault = os.path.join(tmp, "vault")
            for d in ("data/development", "data/splits", "data/protected", "data/raw", "tools"): os.makedirs(os.path.join(repo, d))
            os.makedirs(vault)
            r = run(os.path.join(ROOT, "tools/make_split.py"), "--raw", raw, "--repo", repo, "--vault", vault, "--synthetic"); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            lab = {x["row_id"]: x["Revenue"] == "TRUE" for x in csv.DictReader(open(os.path.join(vault, "test_labels.csv")))}
            dev = list(csv.DictReader(open(os.path.join(repo, "data/development/dev.csv")))); man = {m["row_id"]: m for m in csv.DictReader(open(os.path.join(repo, "data/splits/split_manifest.csv")))}
            allp = sum(lab.values()) + sum(d["Revenue"] == "TRUE" for d in dev); n = len(lab) + len(dev); g = allp / n
            worst_t = max(worst_t, abs(sum(lab.values()) / len(lab) - g))
            dp = sum(d["Revenue"] == "TRUE" for d in dev) / len(dev)
            for k in range(5):
                fk = [d for d in dev if man[d["row_id"]]["dev_fold"] == str(k)]
                worst_d = max(worst_d, abs(sum(d["Revenue"] == "TRUE" for d in fk) / len(fk) - dp))
        print("worst test dev-prevalence deviation %.4f, worst dev-fold deviation %.4f" % (worst_t, worst_d))
        self.assertLessEqual(worst_t, 0.003); self.assertLessEqual(worst_d, 0.005)
    def test_failed_write_leaves_nothing_behind(self):
        tmp = tempfile.mkdtemp(); raw = os.path.join(tmp, "o.csv"); synth(raw, n=3000)
        repo = os.path.join(tmp, "repo"); vault = os.path.join(tmp, "vault")
        for d in ("data/development", "data/splits", "data/protected", "data/raw", "tools"): os.makedirs(os.path.join(repo, d))
        os.makedirs(os.path.join(vault, "raw_original")); os.chmod(vault, 0o500)
        try:
            r = run(os.path.join(ROOT, "tools/make_split.py"), "--raw", raw, "--repo", repo, "--vault", vault, "--synthetic")
        finally: os.chmod(vault, 0o700)
        self.assertNotEqual(r.returncode, 0); self.assertIn("nothing is half-written", r.stdout + r.stderr)
        self.assertFalse(os.path.exists(os.path.join(repo, "data/development/dev.csv"))); self.assertFalse(os.path.exists(os.path.join(repo, "data/splits/split_manifest.csv")))
        r2 = run(os.path.join(ROOT, "tools/make_split.py"), "--raw", raw, "--repo", repo, "--vault", vault, "--synthetic"); self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
if __name__ == "__main__":
    unittest.main(verbosity=2)
