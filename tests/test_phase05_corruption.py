"""Phase 05: synthetic tests of src/ospi_corruption.py (no OSPI data). Run via tools/run_logged.py."""
import os, sys, unittest, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
import ospi_corruption as C
def frame(n=1973, seed=0):
    r = np.random.RandomState(seed); d = {}
    for f in C.FEATS: d[f] = np.where(r.uniform(size=n) < .4, 0.0, r.exponential(10, size=n))       # genuine zeros ~40%
    d["Month"] = r.choice(["Feb", "Nov"], n); d["Region"] = r.randint(1, 5, n); d["SpecialDay"] = r.choice([0.0, 0.4], n)
    rid = r.permutation(100000)[:n]; X = pd.DataFrame(d, index=pd.Index(rid, name="row_id")); y = r.randint(0, 2, n); return X, rid, y
LEVELS = [0.05, 0.10, 0.20, 0.40]
class T(unittest.TestCase):
    def test_zero_level_identity_and_no_change_of_other_columns(self):
        X, rid, y = frame(); M = C.random_cell_mask(rid, "FULL", 0.0, 3); self.assertFalse(M.values.any())
        Z = C.apply_mask(X, M); pd.testing.assert_frame_equal(Z, X.astype(Z.dtypes.to_dict()))        # values identical
        self.assertTrue(X.equals(frame()[0]))                                                              # input not mutated
    def test_exact_counts_per_column_and_denominator(self):
        X, rid, y = frame()
        for panel in ("NPV", "FULL"):
            for rho in LEVELS:
                M = C.random_cell_mask(rid, panel, rho, 0); m = C.n_mask(rho, len(rid))
                self.assertEqual(list(M.columns), C.eligible(panel)); self.assertTrue((M.sum(axis=0) == m).all())
                self.assertAlmostEqual(M.values.mean(), m / len(rid), places=9)                           # eligible-cell fraction == m/n
    def test_nested_across_levels_for_fixed_seed(self):
        _, rid, _ = frame()
        for s in range(10):
            prev = None
            for rho in LEVELS:
                M = C.random_cell_mask(rid, "FULL", rho, s).values
                if prev is not None: self.assertTrue((prev & ~M).sum() == 0)                              # lower-level mask is a subset
                prev = M
    def test_determinism_and_seed_distinctness(self):
        _, rid, _ = frame(); a = C.random_cell_mask(rid, "NPV", .2, 4); b = C.random_cell_mask(rid, "NPV", .2, 4); c = C.random_cell_mask(rid, "NPV", .2, 5)
        self.assertEqual(C.fingerprint(a), C.fingerprint(b)); self.assertNotEqual(C.fingerprint(a), C.fingerprint(c))
        fps = {C.fingerprint(C.random_cell_mask(rid, "NPV", .2, s)) for s in range(10)}; self.assertEqual(len(fps), 10)
    def test_shared_features_identical_across_panels_and_pagevalues_stream_independent(self):
        _, rid, _ = frame()
        for rho in LEVELS:
            for s in (0, 7):
                npv = C.random_cell_mask(rid, "NPV", rho, s); full = C.random_cell_mask(rid, "FULL", rho, s)
                self.assertTrue(full[C.eligible("NPV")].equals(npv))                                       # same realization on the 8 shared features
                self.assertEqual(int(full["PageValues"].sum()), C.n_mask(rho, len(rid)))                  # PageValues masked at the same rate
    def test_independent_of_labels_values_and_row_order(self):
        X, rid, y = frame(); a = C.random_cell_mask(rid, "FULL", .2, 1)
        perm = np.random.RandomState(9).permutation(len(rid)); b = C.random_cell_mask(rid[perm], "FULL", .2, 1)       # shuffled row order
        self.assertTrue(b.reset_index(drop=True).equals(a.iloc[perm].reset_index(drop=True)))                   # a row keeps its mask wherever it sits
        import inspect; self.assertEqual(list(inspect.signature(C.random_cell_mask).parameters), ["row_ids", "panel", "rho", "seed_idx"])
        # statistical sanity: mask frequency does not depend on a label-like or value-like split of rows
        hi = (X["ProductRelated"].values > np.median(X["ProductRelated"])); M = a["ProductRelated"].values
        self.assertLess(abs(M[hi].mean() - M[~hi].mean()), 0.06); self.assertLess(abs(M[y == 1].mean() - M[y == 0].mean()), 0.06)
    def test_genuine_zeros_preserved_and_no_zero_marker(self):
        X, rid, y = frame(); M = C.random_cell_mask(rid, "FULL", .4, 2); Z = C.apply_mask(X, M)
        for f in C.eligible("FULL"):
            m = M[f].values; self.assertTrue(Z[f][m].isna().all()); self.assertTrue((Z[f][~m].values == X[f][~m].values).all())        # unmasked identical
            self.assertEqual(int((Z[f][~m] == 0).sum()), int((X[f][~m] == 0).sum()))                                                      # genuine zeros kept
            self.assertEqual(int((Z[f] == 0).sum()), int((X[f][~m] == 0).sum()))                                                           # no zero introduced as marker
        for f in ["SpecialDay", "Month", "Region"]: self.assertTrue(Z[f].equals(X[f]))                                                     # never-masked columns untouched
    def test_group_outages(self):
        X, rid, y = frame()
        for g, feats in C.CFG["group_outages"].items():
            if "FULL" not in C.CFG["group_outage_panels"][g]: continue
            M = C.group_outage_mask(rid, "FULL", g); Z = C.apply_mask(X, M)
            for f in C.eligible("FULL"): self.assertEqual(Z[f].isna().all(), f in feats); self.assertEqual(bool(Z[f].isna().any()), f in feats)
        with self.assertRaises(ValueError): C.group_outage_mask(rid, "NPV", "pagevalues")                  # PageValues outage undefined without PageValues (ablation is a different manipulation)
        self.assertNotIn("PageValues", C.eligible("NPV"))
        self.assertEqual(sorted(sum(C.CFG["group_outages"].values(), [])), sorted(C.FEATS))                # groups partition the 9 behavioral features
    def test_effective_proportions(self):
        e = C.effective_proportions("NPV", group="counts"); self.assertEqual(e["fraction_of_eligible_behavioral_cells"], 0.375); self.assertEqual(e["fraction_of_all_predictor_cells"], 0.1875)
        e = C.effective_proportions("FULL", group="pagevalues"); self.assertAlmostEqual(e["fraction_of_eligible_behavioral_cells"], 1 / 9, places=3)
        self.assertAlmostEqual(C.effective_proportions("NPV", rho=.2)["fraction_of_all_predictor_cells"], .1); self.assertAlmostEqual(C.effective_proportions("FULL", rho=.2)["fraction_of_all_predictor_cells"], .2 * 9 / 17, places=3)
    def test_enumerated_subsets(self):
        from math import comb
        _, rid, _ = frame()
        for panel, n in (("NPV", 8), ("FULL", 9)):
            for k in (1, 2, 3):
                subs = C.all_subsets(panel, k); self.assertEqual(len(subs), comb(n, k)); self.assertEqual(len(set(subs)), len(subs)); self.assertEqual(subs, C.all_subsets(panel, k))
                M = C.subset_outage_mask(rid, panel, subs[0]); self.assertEqual(int(M.all(axis=0).sum()), k); self.assertEqual(int(M.any(axis=0).sum()), k)
        self.assertEqual((len(C.all_subsets("NPV", 3)), len(C.all_subsets("NPV", 2)), len(C.all_subsets("FULL", 3)), len(C.all_subsets("FULL", 2)), len(C.all_subsets("FULL", 1))), (56, 28, 84, 36, 9))
        for g in ("counts", "durations"): self.assertIn(tuple(sorted(C.CFG["group_outages"][g], key=C.eligible("NPV").index)), C.all_subsets("NPV", 3))          # the semantic groups are members of the enumeration
        self.assertIn(("BounceRates", "ExitRates"), C.all_subsets("NPV", 2))
        with self.assertRaises(ValueError): C.subset_outage_mask(rid, "NPV", ("PageValues",))
    def test_alignment_checked_against_actual_frame_order_and_realized_summary(self):
        X, rid, _ = frame(600); M = C.random_cell_mask(rid, "NPV", .2, 0)
        with self.assertRaises(ValueError): C.apply_mask(X.iloc[::-1], M)                                  # frame rows in another order than the mask ids
        X2 = X.copy(); X2.index = X2.index.values[::-1]
        with self.assertRaises(ValueError): C.apply_mask(X2, M)                                            # same length, wrong ids
        with self.assertRaises(ValueError): C.apply_mask(X.reset_index(drop=True), M)                       # ids missing from the frame
        r = C.realized_summary(M, rho=.2); self.assertEqual(r["masked_cells"], 8 * C.n_mask(.2, 600)); self.assertEqual(r["eligible_cells"], 600 * 8); self.assertEqual(r["nominal_rho"], .2)
        self.assertEqual(set(r["masked_per_column"].values()), {C.n_mask(.2, 600)}); self.assertAlmostEqual(r["realized_fraction_of_eligible_cells"], C.n_mask(.2, 600) / 600)
    def test_mask_never_touches_labels_ids_or_nominal(self):
        X, rid, y = frame(); y0, r0 = y.copy(), rid.copy(); Z = C.apply_mask(X, C.random_cell_mask(rid, "FULL", .4, 0))
        self.assertTrue((y == y0).all() and (rid == r0).all()); self.assertEqual(list(Z.columns), list(X.columns))
class T2(unittest.TestCase):
    def test_unique_ids_required(self):
        with self.assertRaises(ValueError): C.random_cell_mask(np.array([1, 2, 2, 3]), "NPV", .2, 0)
    def test_counts_odd_n_and_real_test_size(self):
        for n in (1001, 1973, 2466, 2467):
            rid = np.arange(n) * 3 + 7
            for rho in (.05, .1, .2, .4): M = C.random_cell_mask(rid, "FULL", rho, 1); self.assertTrue((M.sum(axis=0) == C.n_mask(rho, n)).all())
    def test_mask_is_function_of_evaluated_set_and_apply_checks_it(self):
        rid = np.arange(2000) * 5 + 3; sub = rid[::2]; X, _, _ = frame(2000)
        a = C.random_cell_mask(rid, "NPV", .2, 0); b = C.random_cell_mask(sub, "NPV", .2, 0)
        self.assertTrue(C.random_cell_mask(rid, "NPV", .2, 0).equals(a))                       # same set -> same mask
        agree = (a.values[::2] == b.values).mean(); self.assertLess(agree, 0.9)        # documented: a different set may give different masks (no pairing claim across sets)
        with self.assertRaises(ValueError): C.apply_mask(X.iloc[::2], a)    # mask for another id set is refused
        with self.assertRaises(ValueError): C.apply_mask(X.iloc[::-1], a)   # same ids, different order is refused
    def test_independence_across_columns_and_seeds(self):
        rid = np.arange(2466); cols = []; 
        for s in range(10):
            M = C.random_cell_mask(rid, "FULL", .2, s); cols += [M[f].values.astype(float) for f in C.eligible("FULL")]
        R = np.corrcoef(np.vstack(cols)); np.fill_diagonal(R, 0); self.assertLess(np.abs(R).max(), 0.12)        # 90 mask vectors: SD of a null correlation is about 0.02
    def test_golden_fingerprint_numpy_stability(self):
        rid = np.arange(1973) * 2 + 11; fp = C.fingerprint(C.random_cell_mask(rid, "FULL", .2, 3))
        self.assertEqual(fp, GOLDEN, "mask fingerprint changed: numpy/generator version or code changed (numpy %s)" % np.__version__)
    def test_nullable_integer_dtype(self):
        X, rid, _ = frame(500); X["Administrative"] = X["Administrative"].round().astype("Int64"); Z = C.apply_mask(X, C.random_cell_mask(rid, "NPV", .2, 0))
        self.assertEqual(int(Z["Administrative"].isna().sum()), C.n_mask(.2, 500))
GOLDEN = "b579bd3c94de04e628e633d9676d84ae4c5568c841db25583df48a45abdfcd00"   # generated with numpy 2.1.3, fixed n=1973, FULL, rho=.2, seed 3
if __name__ == "__main__": unittest.main(verbosity=2)
