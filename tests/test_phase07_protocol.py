"""Phase 07 tests: manifest validation (mutation tests), configuration consistency, runner/caching on synthetic tasks. No OSPI data, no model training."""
import copy, json, os, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tools"))
import validate_manifest as V, build_manifest as B, ospi_runner as R
P = json.load(open(os.path.join(ROOT, "configs/protocol_v1.json")))
def _fn(task, path):
    if task.get("boom"): raise RuntimeError("boom")
    with open(path, "w") as fh: fh.write(task["exp_id"])
def _fn2(task, path):
    with open(path, "w") as fh: fh.write(task["exp_id"] + "v2")
class TManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.rows = B.build(); cls.hdr = list(B.COLS)
    def errs(self, rows, profile="full"): return V.validate(P, self.hdr, rows, profile)
    def test_clean_manifest_passes(self): self.assertEqual(self.errs(self.rows), [])
    def test_manifest_file_round_trip_validates(self):
        hdr, rows = V.load_rows(os.path.join(ROOT, "phases/07/experiment_manifest.csv")); self.assertEqual(V.validate(P, hdr, rows), [])                  # the committed file, not only the in-memory build
        self.assertEqual([r["spec_sha256"] for r in rows], [r["spec_sha256"] for r in self.rows])
    def _mut(self, exp_id, **kw):
        rows = copy.deepcopy(self.rows); r = next(x for x in rows if x["exp_id"] == exp_id); r.update({k: str(v) for k, v in kw.items()})
        core = {k: v for k, v in r.items() if k != "spec_sha256"}; r["spec_sha256"] = V.sha(json.dumps(core, sort_keys=True).encode()); return rows           # attacker recomputes the row hash
    def test_row_level_mutations_with_recomputed_hashes_detected(self):
        for eid, kw in [("SEL.NPV.lr.base.c00.f4", {"fold": 9}), ("SEL.NPV.rf.base.c03.f1", {"config_idx": 99}), ("FIN.NPV.rf.base.rand_0.20_s03", {"seed": 7}), ("FIN.NPV.rf.base.rand_0.20_s03", {"features": "Administrative"}),
                        ("SEL.NPV.lr.base.c00.f0", {"treatment": "s2"}), ("FIN.NPV.rf.base.rand_0.20_s03", {"depends_on": "FITF.NPV.lr.base"}), ("FIN.NPV.rf.base.rand_0.20_s03", {"artifact": "results/final_predictions/FIN.NPV.rf.base.rand_0.20_s04.npz"}),
                        ("FIN.NPV.rf.base.rand_0.20_s03", {"tier": "appendix"}) if False else ("NOUT.NPV.rf.o0", {"depends_on": ""})]:
            self.assertTrue(self.errs(self._mut(eid, **kw)), (eid, kw))
    def test_flag_columns_are_compared(self):
        for eid, kw in [("SEL.NPV.lr.base.c00.f0", {"tier": "dev_optional", "optional": "yes"}), ("SEL.NPV.lr.base.c00.f0", {"tier": "core"}), ("DPILOT.NPV.lr.o0.clean", {"fallback_droppable": "yes"}),
                        ("NIN.NPV.lr.o0.i1.c00", {"fallback_droppable": "yes"}), ("FIN.NPV.rf.base.rand_0.20_s03", {"tier": "secondary"}), ("FIN.FULL.rf.base.clean", {"tier": "core"}), ("SEL.NPV.lr.base.c00.f0", {"stage": "2_nested"})]:
            self.assertTrue(self.errs(self._mut(eid, **kw)), (eid, kw))
    def test_swapped_ids_detected(self):
        rows = copy.deepcopy(self.rows); a = next(r for r in rows if r["exp_id"] == "SEL.NPV.lr.base.c00.f0"); b = next(r for r in rows if r["exp_id"] == "SEL.NPV.lr.base.c00.f1"); a["exp_id"], b["exp_id"] = b["exp_id"], a["exp_id"]
        for r in (a, b):
            core = {k: v for k, v in r.items() if k != "spec_sha256"}; r["spec_sha256"] = V.sha(json.dumps(core, sort_keys=True).encode())
        self.assertTrue(self.errs(rows))
    def test_artifact_path_collision_detected(self):
        rows = copy.deepcopy(self.rows); rows[3]["artifact"] = rows[4]["artifact"]; self.assertTrue(any("not unique" in e for e in self.errs(rows)))
    def test_expected_total_and_ids(self):
        self.assertEqual(len(self.rows), 4006); self.assertEqual(len({r["exp_id"] for r in self.rows}), 4006)
    def test_missing_condition_detected(self):
        rows = [r for r in self.rows if r["exp_id"] != "FIN.NPV.rf.base.rand_0.20_s03"]; self.assertTrue(any("FIN" in e for e in self.errs(rows)))
    def test_duplicate_id_detected(self):
        self.assertTrue(any("duplicate" in e for e in self.errs(self.rows + [copy.deepcopy(self.rows[5])])))
    def test_unexpected_extra_row_detected(self):
        x = B.row(exp_id="FIN.NPV.rf.base.rand_0.30_s00", kind="predict_masked", tier="secondary", stage="3b_final_batch", executable_in="final_batch", test_access=True, model="rf", panel="NPV", treatment="base", condition_id="rand:0.30:s00", seed=42, depends_on=["FITF.NPV.rf.base"], artifact="results/final_predictions/x.npz")
        self.assertTrue(self.errs(self.rows + [x]))
    def test_silent_skip_of_a_whole_model_detected(self):
        self.assertTrue(self.errs([r for r in self.rows if not (r["exp_id"].startswith("FIN.") and r["model"] == "xgb" and r["treatment"] == "s1")]))
    def test_tampered_row_detected(self):
        rows = copy.deepcopy(self.rows); rows[10]["seed"] = "7"; self.assertTrue(any("spec hash" in e for e in self.errs(rows)))
    def test_dev_row_cannot_touch_test_access(self):
        rows = copy.deepcopy(self.rows); r = next(x for x in rows if x["exp_id"].startswith("SEL.")); r["test_access"] = "yes"; self.assertTrue(self.errs(rows))
    def test_final_row_requires_final_batch(self):
        rows = copy.deepcopy(self.rows); r = next(x for x in rows if x["exp_id"].startswith("FIN.")); r["executable_in"] = "phase08"; self.assertTrue(self.errs(rows))
    def test_unknown_dependency_detected(self):
        rows = copy.deepcopy(self.rows); next(x for x in rows if x["exp_id"].startswith("FITF."))["depends_on"] = "SELCFG.NOPE.x"; self.assertTrue(any("unknown" in e for e in self.errs(rows)))
    def test_o1_enumeration_complete(self):
        o = [r for r in self.rows if r["exp_id"].startswith("FIN.FULL.lr.base.subset")]; self.assertEqual(len(o), 129); self.assertEqual(len([r for r in self.rows if r["exp_id"].startswith("FIN.NPV.lr.base.subset")]), 84)
    def test_dummy_absent_from_s1_s2_and_o1(self):
        self.assertFalse([r for r in self.rows if r["model"] == "dummy" and (r["treatment"] in ("s1", "s2") or r["condition_id"].startswith("subset"))])
    def test_fallback_profile_counts(self):
        self.assertEqual(self.errs(self.rows, "nested_npv_only"), [])
        self.assertEqual(sum(r["exp_id"].startswith("NIN.") and r["fallback_droppable"] != "yes" for r in self.rows), 720)
    def test_phase07_requires_no_phase08_artifact(self):
        from unittest import mock; real = os.path.exists
        with mock.patch("os.path.exists", side_effect=lambda p: False if "results" in str(p) else real(p)): self.assertEqual(self.errs(self.rows), [])      # validation never needs a Phase 08 artifact: it depends on rules, not on outputs
class TConfig(unittest.TestCase):
    def test_configuration_checks(self): self.assertEqual(V.config_checks(P), [])
class TCompleteness(unittest.TestCase):
    def test_ledger_completeness(self):
        rows = [{"exp_id": f"A{i}", "tier": "dev_mandatory", "optional": "no", "artifact": f"x/a{i}"} for i in range(3)]
        with tempfile.TemporaryDirectory() as d:
            L = os.path.join(d, "l.jsonl")
            with open(L, "w") as fh: fh.write(json.dumps({"exp_id": "A0", "status": "FAILED"}) + "\n" + json.dumps({"exp_id": "ZZ", "status": "DONE"}) + "\n")
            e = V.completeness(rows, L, ["dev_mandatory"]); self.assertTrue(any(x.startswith("FAILED") for x in e) and any("MISSING A1" in x for x in e) and any("UNEXPECTED" in x for x in e))
class TCompleteProfile(unittest.TestCase):
    def test_fallback_profile_ignores_dropped_rows_and_flags_conflicting_duplicates(self):
        rows = [{"exp_id": "A", "tier": "dev_mandatory", "optional": "no", "fallback_droppable": "no", "artifact": "x/a"}, {"exp_id": "B", "tier": "dev_mandatory", "optional": "no", "fallback_droppable": "yes", "artifact": "x/b"}]
        with tempfile.TemporaryDirectory() as d:
            L = os.path.join(d, "l.jsonl")
            with open(L, "w") as fh: fh.write(json.dumps({"exp_id": "A", "status": "DONE", "artifact_sha256": "1"}) + "\n" + json.dumps({"exp_id": "A", "status": "DONE", "artifact_sha256": "2"}) + "\n")
            full = V.completeness(rows, L, ["dev_mandatory"], "full"); fb = V.completeness(rows, L, ["dev_mandatory"], "nested_npv_only")
        self.assertTrue(any("MISSING B" in x for x in full)); self.assertFalse(any("MISSING B" in x for x in fb)); self.assertTrue(any("CONFLICT" in x for x in fb))
class TLedger(unittest.TestCase):
    def setUp(self): self.d = tempfile.mkdtemp(); self.L = os.path.join(self.d, "l.jsonl"); self.A = lambda i: os.path.join(self.d, i + ".txt")
    def w(self, i, text):
        with open(self.A(i), "w") as fh: fh.write(text)
        return R.sha_file(self.A(i))
    def add(self, **e):
        R.append_ledger(self.L, e)
    def test_external_dependency_missing_or_modified_blocks_and_changes_invalidate(self):
        h = self.w("U", "x"); self.add(exp_id="U", status="DONE", cache_key="k", artifact_sha256=h)
        T = [{"exp_id": "D", "spec_sha256": "s", "depends_on": ["U"]}]; comp = lambda t: {"code": "c"}; art = lambda t: self.A(t["exp_id"])
        self.assertEqual(R.run_tasks(T, _fn, self.L, comp, art, artifact_of_id=self.A)["D"], "DONE")
        self.assertEqual(R.run_tasks(T, _fn, self.L, comp, art, artifact_of_id=self.A)["D"], "CACHED")
        with open(self.A("U"), "w") as fh: fh.write("modified")                                                   # dependency modified after the ledger recorded it
        self.assertEqual(R.run_tasks(T, _fn, self.L, comp, art, artifact_of_id=self.A)["D"], "BLOCKED")
        os.remove(self.A("U")); self.assertEqual(R.run_tasks(T, _fn, self.L, comp, art, artifact_of_id=self.A)["D"], "BLOCKED")
        self.assertEqual(R.run_tasks(T, _fn, self.L, comp, art)["D"], "BLOCKED")                                      # external deps without artifact_of_id cannot be verified
    def test_authoritative_history_vs_conflict(self):
        h1 = self.w("A", "v1"); self.add(exp_id="A", status="DONE", cache_key="k1", artifact_sha256=h1)
        h2 = self.w("A", "v2"); self.add(exp_id="A", status="DONE", cache_key="k2", artifact_sha256=h2)            # legitimate recomputation (inputs changed)
        auth, probs, nh = R.authoritative(self.L, self.A); self.assertEqual((list(auth), probs, nh), (["A"], [], 1)); self.assertEqual(auth["A"]["artifact_sha256"], h2)
        h3 = self.w("A", "v3"); self.add(exp_id="A", status="DONE", cache_key="k2", artifact_sha256=h3)            # same inputs, different result
        self.assertTrue(any("CONFLICT" in p for p in R.authoritative(self.L, self.A)[1]))
        with open(self.A("A"), "w") as fh: fh.write("tampered"); 
        self.assertTrue(any("MODIFIED" in p for p in R.authoritative(self.L, self.A)[1]))
    def test_conflict_detected_across_whole_history_and_upstream_set_checked(self):
        h1 = self.w("A", "1"); self.add(exp_id="A", status="DONE", cache_key="k", artifact_sha256=h1); self.add(exp_id="A", status="DONE", cache_key="k", artifact_sha256="other"); h3 = self.w("A", "3"); self.add(exp_id="A", status="DONE", cache_key="k2", artifact_sha256=h3)
        self.assertTrue(any("CONFLICT" in p for p in R.authoritative(self.L, self.A)[1]))
    def test_completeness_requires_matching_upstream_set(self):
        rows = [{"exp_id": i, "tier": "dev_mandatory", "optional": "no", "fallback_droppable": "no", "artifact": os.path.relpath(self.A(i), ROOT), "depends_on": dp} for i, dp in (("U", ""), ("D", "U"))]
        h = self.w("U", "u"); d = self.w("D", "d"); self.add(exp_id="U", status="DONE", cache_key="a", artifact_sha256=h, upstream_artifact_sha256={}); self.add(exp_id="D", status="DONE", cache_key="b", artifact_sha256=d, upstream_artifact_sha256={})
        self.assertTrue(any("upstream set" in e for e in V.completeness(rows, self.L, ["dev_mandatory"])))                # truncated dependencies
        self.add(exp_id="D", status="DONE", cache_key="b", artifact_sha256=d, upstream_artifact_sha256={"U": h}); self.assertEqual(V.completeness(rows, self.L, ["dev_mandatory"]), [])
        self.add(exp_id="D", status="DONE", cache_key="b", artifact_sha256=d); self.assertTrue(any("no upstream fingerprint" in e for e in V.completeness(rows, self.L, ["dev_mandatory"])))      # legacy entry
    def test_completeness_flags_stale_downstream(self):
        rows = [{"exp_id": i, "tier": "dev_mandatory", "optional": "no", "fallback_droppable": "no", "artifact": os.path.relpath(self.A(i), ROOT), "depends_on": ("U" if i == "D" else "")} for i in ("U", "D")]
        h = self.w("U", "u1"); d = self.w("D", "d1"); self.add(exp_id="U", status="DONE", cache_key="a", artifact_sha256=h, upstream_artifact_sha256={}); self.add(exp_id="D", status="DONE", cache_key="b", artifact_sha256=d, upstream_artifact_sha256={"U": h})
        self.assertEqual(V.completeness(rows, self.L, ["dev_mandatory"]), [])
        h2 = self.w("U", "u2"); self.add(exp_id="U", status="DONE", cache_key="a2", artifact_sha256=h2)               # upstream recomputed, downstream not
        self.assertTrue(any(e.startswith("STALE D") for e in V.completeness(rows, self.L, ["dev_mandatory"])))
class TFreezeIntegrity(unittest.TestCase):
    def test_environment_and_decision_fingerprints_are_checked(self):
        import copy as c
        rec = json.load(open(os.path.join(ROOT, "phases/07/freeze_record.json"))); self.assertIn("pip_freeze_sha256", rec); self.assertFalse([e for e in V.freeze_checks(os.path.join(ROOT, "phases/07/freeze_record.json")) if "pip freeze" in e or "decision" in e or "environment" in e])
        with tempfile.TemporaryDirectory() as d:
            bad = c.deepcopy(rec); bad["pip_freeze_sha256"] = "0" * 64; q = os.path.join(d, "r.json"); json.dump(bad, open(q, "w")); self.assertTrue(any("pip freeze" in e for e in V.freeze_checks(q)))
            bad = c.deepcopy(rec); bad["frozen_decisions_sha256"] = "0" * 64; json.dump(bad, open(q, "w")); self.assertTrue(any("decision" in e for e in V.freeze_checks(q)))
    def test_status_and_later_rows_do_not_change_frozen_decision_hash(self):
        import csv as _c
        base = V.frozen_decisions_sha(); p = os.path.join(ROOT, "registers/decisions.csv"); orig = open(p, newline="").read()
        try:
            rows = list(_c.reader(open(p, newline=""))); h = rows[0]; rows[-1][h.index("status")] = "CHANGED-STATUS"; rows.append(["D-9999"] + [""] * (len(h) - 1))
            with open(p, "w", newline="") as fh: _c.writer(fh).writerows(rows)
            self.assertEqual(V.frozen_decisions_sha(), base)
            rows[10 if False else [r[0] for r in rows].index("D-0077")][h.index("choice")] += " edited"
            with open(p, "w", newline="") as fh: _c.writer(fh).writerows(rows); self.assertNotEqual(V.frozen_decisions_sha(), base)
        finally:
            with open(p, "w", newline="") as fh: fh.write(orig)
class TRunner(unittest.TestCase):
    def setUp(self): self.d = tempfile.mkdtemp(); self.L = os.path.join(self.d, "led.jsonl")
    def tasks(self, n=4, **kw):
        T = [{"exp_id": f"T{i}", "spec_sha256": f"s{i}", "depends_on": ([f"T{i-1}"] if i else [])} for i in range(n)]
        for k, v in kw.items(): T[int(k[1:])].update(v)
        return T
    art = lambda self, t: os.path.join(self.d, t["exp_id"] + ".txt")
    comp = lambda self, t: {"code": "c1", "train": "t1"}
    def test_runs_then_caches_then_invalidates(self):
        s = R.run_tasks(self.tasks(), _fn, self.L, self.comp, self.art, workers=2); self.assertEqual(set(s.values()), {"DONE"})
        s = R.run_tasks(self.tasks(), _fn, self.L, self.comp, self.art, workers=2); self.assertEqual(set(s.values()), {"CACHED"})
        s = R.run_tasks(self.tasks(), _fn, self.L, lambda t: {"code": "c2", "train": "t1"}, self.art, workers=2); self.assertEqual(set(s.values()), {"DONE"})       # code hash changed -> rerun
        with open(self.art({"exp_id": "T2"}), "w") as fh: fh.write("tampered")
        s = R.run_tasks(self.tasks(), _fn, self.L, lambda t: {"code": "c2", "train": "t1"}, self.art, workers=2); self.assertEqual(s["T2"], "DONE"); self.assertEqual(s["T1"], "CACHED")   # artifact hash mismatch -> rerun
    def test_failure_blocks_dependents_and_is_logged(self):
        s = R.run_tasks(self.tasks(T1={"boom": True}), _fn, self.L, self.comp, self.art, workers=2); self.assertEqual((s["T0"], s["T1"], s["T2"], s["T3"]), ("DONE", "FAILED", "BLOCKED", "BLOCKED"))
        self.assertEqual(R.read_ledger(self.L)["T1"]["status"], "FAILED"); self.assertIn("boom", R.read_ledger(self.L)["T1"]["error"])
    def test_upstream_change_invalidates_downstream(self):
        R.run_tasks(self.tasks(), _fn, self.L, self.comp, self.art, workers=2)
        T = self.tasks(); T[0]["spec_sha256"] = "changed"; s = R.run_tasks(T, _fn, self.L, self.comp, self.art, workers=2)                    # T0 reruns; its artifact content is identical, so downstream may stay cached
        self.assertEqual(s["T0"], "DONE")
        T = self.tasks(); T[0]["spec_sha256"] = "changed2"; s = R.run_tasks(T, _fn2, self.L, self.comp, self.art, workers=2)
        self.assertEqual(s["T0"], "DONE"); self.assertEqual(set(s[k] for k in ("T1", "T2", "T3")), {"DONE"})                                    # upstream artifact hash changed -> every downstream task reruns
    def test_worker_cap_and_duplicate_ids_and_incomplete_key(self):
        with self.assertRaises(ValueError): R.run_tasks(self.tasks() + [self.tasks()[0]], _fn, self.L, self.comp, self.art)
        with self.assertRaises(ValueError): R.cache_key("s", {"code": "", "train": "t"})
        self.assertEqual(R.MAX_WORKERS_HARD_CAP, 6)
if __name__ == "__main__": unittest.main(verbosity=2)
