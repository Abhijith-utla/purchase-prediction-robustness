"""Phase 06: SYNTHETIC checks of src/ospi_stats.py against known outcomes. Not OSPI results. Run via tools/run_logged.py."""
import os, sys, unittest, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
import ospi_stats as S
from sklearn.metrics import average_precision_score, roc_auc_score
def make_y(n=2400, seed=0, prev=.155):
    r = np.random.RandomState(seed); return (r.uniform(size=n) < prev).astype(int)
def scores(y, mu, seed, lam=0.0, shared=None, rho=0.5):
    r = np.random.RandomState(seed); e = r.normal(size=len(y)); base = rho * (shared if shared is not None else 0) + np.sqrt(1 - rho ** 2) * e if shared is not None else e
    z = mu * y + base
    if lam: z = (1 - lam) * z + lam * np.random.RandomState(seed + 999).normal(size=len(y))
    return z
class TMetrics(unittest.TestCase):
    def test_ap_matches_sklearn_with_ties_and_weights_equal_duplication(self):
        r = np.random.RandomState(1); y = (r.uniform(size=600) < .2).astype(int); s = np.round(r.normal(size=600) + y, 1)
        self.assertAlmostEqual(S.average_precision(y, s), average_precision_score(y, s), places=12)
        w = r.randint(0, 4, size=600); self.assertAlmostEqual(S.average_precision(y, s, w), average_precision_score(np.repeat(y, w), np.repeat(s, w)), places=12)
        self.assertAlmostEqual(float(S.weighted_roc_auc_batch(y, s, w[None, :])[0]), roc_auc_score(np.repeat(y, w), np.repeat(s, w)), places=12)
    def test_ap_is_not_trapezoidal_pr_auc(self):
        r = np.random.RandomState(0); y = (r.uniform(size=500) < .2).astype(int); s = np.round(r.normal(size=500) + y, 1)
        ap = S.average_precision(y, s); tz = S.trapezoid_pr_auc(y, s); self.assertAlmostEqual(ap, average_precision_score(y, s), places=12); self.assertGreater(abs(ap - tz), 5e-3)   # different quantities (trapezoid interpolates; direction not guaranteed)
        self.assertAlmostEqual(S.average_precision(np.array([0, 0, 1, 1]), np.array([.1, .4, .35, .8])), 5 / 6); self.assertLess(S.trapezoid_pr_auc(np.array([0, 0, 1, 1]), np.array([.1, .4, .35, .8])), 5 / 6)
    def test_constant_scores_ap_equals_weighted_prevalence_and_perfect_is_one(self):
        y = make_y(); w = np.random.RandomState(2).randint(0, 3, size=len(y)).astype(float)
        self.assertAlmostEqual(S.average_precision(y, np.zeros(len(y))), y.mean(), places=12); self.assertAlmostEqual(S.average_precision(y, np.zeros(len(y)), w), (w * y).sum() / w.sum(), places=12)
        self.assertAlmostEqual(S.average_precision(y, y.astype(float)), 1.0)
    def test_edge_cases(self):
        y = make_y(); s = np.random.RandomState(0).normal(size=len(y))
        with self.assertRaises(ValueError): S.average_precision(y, np.where(np.arange(len(y)) == 3, np.nan, s))
        with self.assertRaises(ValueError): S.average_precision(y, np.where(np.arange(len(y)) == 3, np.inf, s))
        W = np.ones((2, len(y))); W[1, y == 1] = 0                                              # replicate with no positives
        ap = S.weighted_ap_batch(y, s, W); self.assertFalse(np.isnan(ap[0])); self.assertTrue(np.isnan(ap[1]))
        m = S.threshold_metrics_batch(y, s, t=1e9, W=np.ones((1, len(y))))                         # no predicted positives
        self.assertTrue(m["precision_undefined"][0]); self.assertEqual(m["precision"][0], 0.0); self.assertEqual(m["f1"][0], 0.0); self.assertEqual(m["recall"][0], 0.0)
        m2 = S.threshold_metrics_batch(y, s, t=-1e9, W=np.ones((1, len(y)))); self.assertAlmostEqual(m2["recall"][0], 1.0); self.assertAlmostEqual(m2["precision"][0], y.mean())
    def test_threshold_selection_and_fixed_threshold_metrics(self):
        r = np.random.RandomState(3); y = (r.uniform(size=1000) < .2).astype(int); s = 2 * y + r.normal(size=1000); t = S.select_threshold_f1(y, s)
        grid = np.unique(s); f = [S.threshold_metrics_batch(y, s, g, np.ones((1, 1000)))["f1"][0] for g in grid]; self.assertAlmostEqual(S.threshold_metrics_batch(y, s, t, np.ones((1, 1000)))["f1"][0], max(f), places=10)
        self.assertEqual(S.select_threshold_f1(y, np.zeros(1000)), 0.0)                              # constant scores: predict all positive
class TBootstrap(unittest.TestCase):
    def test_group_weights_share_multiplicity_and_are_deterministic(self):
        g = np.array([0, 0, 1, 2, 2, 2, 3, 4]); W = S.group_bootstrap_weights(g, 50, 1); self.assertTrue((W[:, 0] == W[:, 1]).all() and (W[:, 3] == W[:, 4]).all() and (W[:, 4] == W[:, 5]).all())
        self.assertTrue(np.array_equal(W, S.group_bootstrap_weights(g, 50, 1))); self.assertFalse(np.array_equal(W, S.group_bootstrap_weights(g, 50, 2))); self.assertTrue((W[:, [0, 2, 3, 6, 7]].sum(axis=1) == 5).all())
    def test_pairing_self_contrast_zero_and_variance_reduction(self):
        y = make_y(seed=4); g = np.arange(len(y)); W = S.group_bootstrap_weights(g, 600, 5); a = scores(y, 1.5, 11)
        _, ra = S.condition_ap(y, a, W); _, rb = S.condition_ap(y, a, W); self.assertTrue(np.array_equal(ra - rb, np.zeros(600)))                       # same model, same resample: exactly 0
        b = a + 0.3 * np.random.RandomState(12).normal(size=len(y)); _, rb2 = S.condition_ap(y, b, W); W2 = S.group_bootstrap_weights(g, 600, 6); _, rb3 = S.condition_ap(y, b, W2)
        self.assertLess((ra - rb2).std(), (ra - rb3).std() / 2)                                                                                 # paired resampling shrinks contrast variance
    def test_coverage_of_group_bootstrap_difference(self):
        def pop(seed, n): 
            y = make_y(n, seed); return y, scores(y, 1.6, seed + 1), scores(y, 1.0, seed + 2)
        y, a, b = pop(500, 400000); truth = S.average_precision(y, a) - S.average_precision(y, b); hit = 0; R = 120
        for k in range(R):
            y, a, b = pop(1000 + 3 * k, 1500); g = np.arange(len(y)); W = S.group_bootstrap_weights(g, 300, k); d = S.condition_ap(y, a, W)[1] - S.condition_ap(y, b, W)[1]; th = S.average_precision(y, a) - S.average_precision(y, b)
            lo, hi = S.marginal_ci(d, .05); hit += (lo <= truth <= hi)
        self.assertGreater(hit / R, 0.88); self.assertLess(hit / R, 1.0)
    def test_two_way_wider_than_session_only(self):
        y = make_y(seed=7); g = np.arange(len(y)); B = 400; W = S.group_bootstrap_weights(g, B, 3); idx = S.draw_resample(B, 10, 3)
        draws = np.stack([scores(y, 1.2, 100 + d, lam=0.5) for d in range(10)]); _, r2 = S.condition_ap(y, draws, W, idx, "two_way"); _, r1 = S.condition_ap(y, draws, W, idx, "session_only")
        self.assertGreater(r2.std(), r1.std()); self.assertAlmostEqual(S.condition_ap(y, draws, W, idx)[0], np.mean([S.average_precision(y, draws[d]) for d in range(10)]), places=12)
    def test_max_t_wider_than_marginal_and_zero_variance_contrast(self):
        r = np.random.RandomState(0); TB = r.normal(size=(2000, 6)); th = np.zeros(6); lo, hi, c, se, nb = S.max_t_intervals(th, TB, .05); mlo, mhi = S.marginal_ci(TB, .05)
        self.assertTrue((hi - lo > mhi - mlo).all()); self.assertGreater(c, 1.96)
        TB[:, 2] = 0.3; lo, hi, c, se, nb = S.max_t_intervals(np.array([0, 0, 0.3, 0, 0, 0]), TB, .05); self.assertEqual(lo[2], hi[2])        # identical predictions: zero-width contrast
class THypothesis(unittest.TestCase):
    """Known-outcome scenarios for the H1 cell logic with the full pipeline (resampling, max-t per family, classification). Synthetic only."""
    def run_scenario(self, mu_a, mu_b, lam_a_c, lam_b_c, identical_c=False, seed=0, B=1500):
        y = make_y(2400, seed); g = np.arange(len(y)); W = S.group_bootstrap_weights(g, B, seed); idx = S.draw_resample(B, 10, seed); sh = np.random.RandomState(seed + 5).normal(size=len(y))
        a0, b0 = scores(y, mu_a, seed + 10, shared=sh), scores(y, mu_b, seed + 20, shared=sh)
        def cond(draws):
            A = []; Bm = []
            for d in range(draws):
                if identical_c: v = np.random.RandomState(seed + 300 + d).normal(size=len(y)); A.append(v); Bm.append(v)
                else: A.append((1 - lam_a_c) * a0 + lam_a_c * np.random.RandomState(seed + 400 + d).normal(size=len(y))); Bm.append((1 - lam_b_c) * b0 + lam_b_c * np.random.RandomState(seed + 500 + d).normal(size=len(y)))
            return np.stack(A), np.stack(Bm)
        ca, cb = cond(10); ga, gb = cond(1); ga, gb = ga[0], gb[0]
        pa, ra = S.condition_ap(y, a0, W); pb, rb = S.condition_ap(y, b0, W); pca, rca = S.condition_ap(y, ca, W, idx); pcb, rcb = S.condition_ap(y, cb, W, idx); pga, rga = S.condition_ap(y, ga, W); pgb, rgb = S.condition_ap(y, gb, W)
        dch = np.array([pa - pb]); dcb = (ra - rb)[:, None]; dh = np.array([[pca - pcb, pga - pgb]]); dbt = np.stack([rca - rcb, rga - rgb], axis=1)[:, None, :]
        cells, ints, crit, nvalid = S.h1_analysis(dch, dcb, dh, dbt, delta_eq=0.02, n_pairs=1, n_conditions=2)
        return {"rand": cells[(0, 0)], "group": cells[(0, 1)]}
    def test_persisted_meaningful(self):
        r = self.run_scenario(2.0, 1.0, .3, .3); self.assertEqual(r, {"rand": "persisted_meaningful", "group": "persisted_meaningful"})
        v = S.h1_verdict({(0, 0): r["rand"], (0, 1): r["group"]}, n_pairs=1, n_conditions=2); self.assertEqual((v["status"], v["scope"]), ("supported", "complete_ordering"))
    def test_credible_reversal_with_magnitude(self):
        r = self.run_scenario(2.0, 1.2, .95, .0); self.assertEqual(r, {"rand": "reversed_credible_meaningful", "group": "reversed_credible_meaningful"}); v = S.h1_verdict({(0, 0): r["rand"], (0, 1): r["group"]}, n_pairs=1, n_conditions=2)
        self.assertEqual(v["status"], "falsified"); self.assertEqual(v["reversal_magnitudes"], ["meaningful"])
    def test_ordering_lost_pure_noise_equivalence_only_where_interval_is_inside_margin(self):
        r = self.run_scenario(2.0, 1.0, 1.0, 1.0); self.assertEqual(r, {"rand": "equivalent_at_c", "group": "ordering_unresolved_at_c"})
        self.assertEqual(S.h1_verdict({(0, 0): r["rand"], (0, 1): r["group"]}, n_pairs=1, n_conditions=2)["status"], "not_supported")
    def test_identical_predictions_zero_width_equivalence(self):
        r = self.run_scenario(2.0, 1.0, 1.0, 1.0, identical_c=True); self.assertEqual(set(r.values()), {"equivalent_at_c"})
    def test_unresolved_at_clean_is_no_claim_and_inconclusive(self):
        r = self.run_scenario(1.5, 1.5, .3, .3, seed=2); self.assertTrue(all(v.startswith("no_claim") for v in r.values())); self.assertEqual(S.h1_verdict({(0, 0): r["rand"], (0, 1): r["group"]}, n_pairs=1, n_conditions=2)["status"], "inconclusive")
    def test_clean_not_confirmed_is_contradictory(self):
        r = self.run_scenario(1.0, 2.0, .3, .3); self.assertTrue(all(v.startswith("clean_not_confirmed") for v in r.values())); self.assertEqual(S.h1_verdict({(0, 0): r["rand"], (0, 1): r["group"]}, n_pairs=1, n_conditions=2)["status"], "contradictory")
    def test_interval_classes_cover_every_case(self):
        d = .02; cases = [((.03, .2), "meaningful_pos"), ((.005, .015), "negligible_pos"), ((.005, .03), "resolved_pos_uncertain"), ((.0, .01), "equivalent"), ((-.01, .01), "equivalent"), ((-.05, .05), "unresolved"), ((-.015, -.005), "negligible_neg"),
                          ((-.03, -.005), "resolved_neg_uncertain"), ((-.2, -.03), "meaningful_neg"), ((.0, .03), "unresolved")]
        for (lo, hi), want in cases: self.assertEqual(S.interval_class(lo, hi, d), want, (lo, hi))
    def test_cell_labels_separate_direction_from_magnitude(self):
        c = S.classify_h1_cell
        self.assertEqual(c((.05, .09), (.001, .012), (-.09, -.04), .02), "persisted_negligible"); self.assertEqual(c((.05, .09), (.005, .04), (-.09, -.01), .02), "persisted_uncertain_magnitude")
        self.assertEqual(c((.05, .09), (.05, .09), (-.02, .02), .02), "persisted_meaningful"); self.assertEqual(c((.05, .09), (-.1, .1), (-.2, .05), .02), "ordering_unresolved_at_c")
        self.assertEqual(c((.05, .09), (-.005, .005), (-.1, -.05), .02), "equivalent_at_c"); self.assertEqual(c((.05, .09), (-.2, -.1), (-.3, -.05), .02), "reversed_credible_meaningful")
        self.assertEqual(c((.05, .09), (-.012, -.002), (-.1, -.03), .02), "reversed_credible_negligible"); self.assertEqual(c((.05, .09), (-.2, -.1), (-.3, .05), .02), "opposite_sign_change_unresolved")
        self.assertEqual(c((.001, .012), (.0, .05), (-.01, .04), .02), "no_claim:negligible_pos"); self.assertEqual(c((-.005, .005), (.0, .05), (-.01, .04), .02), "no_claim:equivalent")
        self.assertEqual(c((-.2, -.1), (.0, .05), (-.01, .04), .02), "clean_not_confirmed:meaningful_neg"); self.assertEqual(c((-.015, -.005), (.0, .05), (-.01, .04), .02), "no_claim:negligible_neg")
    def test_verdict_scope_never_lets_unresolved_pairs_support_complete_persistence(self):
        v = S.h1_verdict({(0, 0): "persisted_meaningful", (1, 0): "no_claim:unresolved", (2, 0): "persisted_meaningful"}, n_conditions=1)
        self.assertEqual((v["status"], v["scope"], v["n_eligible_pairs"], v["excluded_pairs"]), ("supported", "resolved_pairs_only", 2, {1: "no_claim:unresolved"}))
        v = S.h1_verdict({(0, 0): "persisted_meaningful", (1, 0): "persisted_meaningful", (2, 0): "persisted_meaningful"}, n_conditions=1); self.assertEqual((v["status"], v["scope"]), ("supported", "complete_ordering"))
        self.assertEqual(S.h1_verdict({(0, 0): "persisted_meaningful", (0, 1): "persisted_uncertain_magnitude"}, n_pairs=1, n_conditions=2)["status"], "supported_direction_only")
        self.assertEqual(S.h1_verdict({(0, 0): "persisted_meaningful", (0, 1): "persisted_negligible"}, n_pairs=1, n_conditions=2)["status"], "not_supported")
        self.assertEqual(S.h1_verdict({(0, 0): "reversed_credible_meaningful", (1, 0): "clean_not_confirmed:meaningful_neg"}, n_pairs=2, n_conditions=1)["status"], "falsified")
        v = S.h1_verdict({(0, 0): "reversed_credible_negligible", (0, 1): "persisted_meaningful"}, n_pairs=1, n_conditions=2); self.assertEqual((v["status"], v["negligible_reversals"]), ("not_supported", 1))        # direction reversed but practically negligible: not a falsification
        self.assertEqual(S.h1_verdict({(0, 0): "reversed_credible_uncertain_magnitude"}, n_pairs=1, n_conditions=1)["status"], "falsified")
        with self.assertRaises(ValueError): S.h1_verdict({(0, 0): "persisted_meaningful", (0, 1): "no_claim:equivalent"}, n_pairs=1, n_conditions=2)                           # eligibility must be constant within a pair
        self.assertEqual(S.h1_verdict({(0, 0): "no_claim:unresolved", (1, 0): "no_claim:equivalent", (2, 0): "no_claim:negligible_pos"}, n_conditions=1)["status"], "inconclusive")
class TFamilies(unittest.TestCase):
    def synth_stats(self, seed, n, B, K=4):
        """3 models, K conditions (condition 0 = random masking with 10 draws, others deterministic outages) -> the registered 3 + 12 + 12 contrast design."""
        y = make_y(n, seed); g = np.arange(n); W = S.group_bootstrap_weights(g, B, seed); idx = S.draw_resample(B, 10, seed)
        M = [scores(y, mu, seed + 10 * (i + 1)) for i, mu in enumerate((1.7, 1.3, 1.0))]; lam = [(0.3, 0.5, 0.2), (0.6, 0.2, 0.4), (0.1, 0.7, 0.3), (0.5, 0.5, 0.0)]
        def cond(i, k):
            if k == 0: return np.stack([(1 - lam[0][i]) * M[i] + lam[0][i] * np.random.RandomState(seed + 1000 + 17 * i + d).normal(size=n) for d in range(10)])
            return (1 - lam[k][i]) * M[i] + lam[k][i] * np.random.RandomState(seed + 2000 + 31 * i + k).normal(size=n)
        ap = [S.condition_ap(y, m, W) for m in M]; cp = [[S.condition_ap(y, cond(i, k), W, idx if k == 0 else None) for k in range(K)] for i in range(3)]; pairs = [(0, 1), (0, 2), (1, 2)]
        dcl = np.array([ap[a][0] - ap[b][0] for a, b in pairs]); dclb = np.column_stack([ap[a][1] - ap[b][1] for a, b in pairs])
        dc = np.array([[cp[a][k][0] - cp[b][k][0] for k in range(K)] for a, b in pairs]); dcb = np.stack([np.column_stack([cp[a][k][1] - cp[b][k][1] for k in range(K)]) for a, b in pairs], axis=1)
        return dcl, dclb, dc, dcb
    def test_full_registered_design_shapes_pairing_and_finiteness(self):
        dcl, dclb, dc, dcb = self.synth_stats(5, 1500, 300); cells, ints, crit, nvalid = S.h1_analysis(dcl, dclb, dc, dcb, 0.02, min_valid_abs=None)
        self.assertEqual(len(cells), 12); self.assertEqual(sum(np.size(v[0]) for v in ints.values()), 3 + 12 + 12)                     # 3 + 12 + 12 = 27 contrasts
        self.assertEqual(dclb.shape, (300, 3)); self.assertEqual(dcb.shape, (300, 3, 4)); self.assertTrue(all(np.isfinite(v[0]).all() and np.isfinite(v[1]).all() for v in ints.values()))
        self.assertEqual(set(nvalid.values()), {300}); self.assertTrue(all(c > 1.5 for c in crit.values()))
        with self.assertRaises(ValueError): S.h1_analysis(dcl, dclb[:, :2], dc, dcb, 0.02)
        with self.assertRaises(ValueError): S.h1_analysis(np.array([np.nan, 0, 0]), dclb, dc, dcb, 0.02)
    def test_degenerate_contrast_and_nan_replicates(self):
        dcl, dclb, dc, dcb = self.synth_stats(6, 1200, 200); dc2 = dc.copy(); dcb2 = dcb.copy(); dc2[0, 1] = 0.0; dcb2[:, 0, 1] = 0.0                    # one corrupted contrast identically zero
        cells, ints, crit, nv = S.h1_analysis(dcl, dclb, dc2, dcb2, 0.02, min_valid_abs=None); self.assertEqual(ints["B"][0][0, 1], 0.0); self.assertEqual(ints["B"][1][0, 1], 0.0)
        dclb3 = dclb.copy(); dclb3[:5, 0] = np.nan; cells, ints, crit, nv = S.h1_analysis(dcl, dclb3, dc, dcb, 0.02, min_valid_abs=None); self.assertEqual(nv["A"], 195)    # nan replicates dropped and counted
    def test_h3c_family_defined_with_panel_specific_intervals(self):
        r = np.random.RandomState(0); P, K, B = 3, 5, 400; base = r.normal(0.1, .0, size=(P, K)); noise = r.normal(0, .01, size=(B, P, K))
        dN = np.abs(base) + .05; dF = -(np.abs(base) + .05)                                                       # opposite resolved signs in the two panels
        res, info = S.h3c_analysis(dN, dN[None] + noise, dF, dF[None] + noise, 0.02, min_valid_abs=None); self.assertEqual(info["n_intervals"], 3 * 3 * 5); self.assertEqual(set(res.values()), {"panel_dependent_ordering"})
        res2, _ = S.h3c_analysis(dN, dN[None] + noise, dN + .001, dN[None] + .001 + noise, 0.02, min_valid_abs=None); self.assertEqual(set(res2.values()), {"panels_equivalent"})
        res3, _ = S.h3c_analysis(dN * 0, dN[None] * 0 + noise * 10, dN * 0, dN[None] * 0 + noise * 10 + r.normal(0, .02, size=(B, P, K)), 0.02, min_valid_abs=None); self.assertNotIn("panel_dependent_ordering", set(res3.values()))
class TValidation(unittest.TestCase):
    def test_input_validation(self):
        y = make_y(); s = np.random.RandomState(0).normal(size=len(y))
        with self.assertRaises(ValueError): S.average_precision(np.where(y == 1, 2, y), s)                          # non-binary labels
        with self.assertRaises(ValueError): S.average_precision(y, s[:-1])                                            # length mismatch
        with self.assertRaises(ValueError): S.average_precision(y, s.reshape(-1, 1))                                  # score dimension
        with self.assertRaises(ValueError): S.average_precision(y, s, -np.ones(len(y)))                               # negative weights
        with self.assertRaises(ValueError): S.average_precision(y, s, np.zeros(len(y)))                               # no positive weight
        with self.assertRaises(ValueError): S.weighted_ap_batch(y, s, np.ones((3, len(y) - 1)))                       # weight shape
        with self.assertRaises(ValueError): S.weighted_ap_batch(y, s, np.where(np.arange(len(y)) == 0, np.nan, 1.0)[None, :])
    def test_relative_degradation_zero_and_negative_clean_ap(self):
        r = S.relative_degradation(np.array([0.0, -0.1, 0.5, 0.4]), np.array([0.1, 0.1, 0.25, 0.5])); self.assertTrue(np.isnan(r[0]) and np.isnan(r[1])); self.assertAlmostEqual(r[2], 0.5); self.assertAlmostEqual(r[3], -0.25)
    def test_dummy_threshold_not_assumed_constant_oof(self):
        y = make_y(); f = [np.full(480, p) for p in (0.1546, 0.1549, 0.1547)]; pooled = np.concatenate(f); self.assertGreater(len(set(pooled.tolist())), 1)       # pooled OOF Dummy scores differ across folds
        t = S.dummy_threshold(pooled); self.assertEqual(t, 0.0); self.assertEqual(S.dummy_threshold(np.full(5, 0.9)), 0.0)                          # predefined always-positive rule, data-independent
        with self.assertRaises(ValueError): S.dummy_threshold(np.array([0.1, 1.2]))
        t = S.dummy_threshold(np.full(len(y), 0.1547)); m = S.threshold_metrics_batch(y, np.full(len(y), 0.1547), t, np.ones((1, len(y)))); self.assertAlmostEqual(m["recall"][0], 1.0); self.assertAlmostEqual(m["precision"][0], y.mean())
    def test_bootstrap_failure_rules(self):
        import warnings
        r = np.random.default_rng(0); th = np.zeros(3); TB = r.normal(size=(2000, 3))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); bad = TB.copy(); bad[:10, 0] = np.nan; S.max_t_intervals(th, bad, 0.05); self.assertTrue(any("dropped" in str(x.message) for x in w))   # warning rule
        bad = TB.copy(); bad[:200, 0] = np.nan
        with self.assertRaises(S.BootstrapFailure): S.max_t_intervals(th, bad, 0.05)                      # >5% invalid -> failure, not just counted
        with self.assertRaises(S.BootstrapFailure): S.max_t_intervals(th, TB[:900], 0.05)                  # absolute minimum 1000
        with warnings.catch_warnings(): warnings.simplefilter("error"); S.max_t_intervals(th, TB, 0.05)    # clean run: no warning
    def test_h1_verdict_requires_full_3x4_grid(self):
        full = {(p, k): "persisted_meaningful" for p in range(3) for k in range(4)}; self.assertEqual(S.h1_verdict(full)["scope"], "complete_ordering")
        for drop in [(0, 0), (2, 3)]:
            m = dict(full); del m[drop]
            with self.assertRaises(ValueError): S.h1_verdict(m)
        with self.assertRaises(ValueError): S.h1_verdict({k: v for k, v in full.items() if k[0] < 2})       # missing pair
        extra = dict(full); extra[(3, 0)] = "persisted_meaningful"
        with self.assertRaises(ValueError): S.h1_verdict(extra)
        with self.assertRaises(ValueError): S.h1_analysis(np.zeros(2), np.zeros((2000, 2)), np.zeros((2, 4)), np.zeros((2000, 2, 4)), 0.02)   # not 3 x 4
    def test_h3c_returns_endpoints_and_estimates(self):
        r = np.random.default_rng(3); dN = r.normal(0.05, .01, (3, 5)); dF = dN + 0.01; noise = r.normal(0, .005, (1200, 3, 5))
        res, info = S.h3c_analysis(dN, dN[None] + noise, dF, dF[None] + noise, 0.02, min_valid_abs=None); e = info["endpoints"]
        self.assertEqual(set(e), {f"{a}_{b}" for a in ("npv", "full", "contrast") for b in ("hat", "lo", "hi")})
        for k, v in e.items(): self.assertEqual(v.shape, (3, 5)); self.assertTrue(np.isfinite(v).all())
        self.assertTrue((e["npv_lo"] <= e["npv_hat"]).all() and (e["npv_hat"] <= e["npv_hi"]).all()); np.testing.assert_allclose(e["contrast_hat"], dF - dN)
if __name__ == "__main__": unittest.main(verbosity=2)
