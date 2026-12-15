import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src3.kernel import KernelNW, LocalLinear
from src3.data import fit_encoder, transform
from src3.evaluate import bootstrap_pooled_day


def frame(n=4, block="s1|1"):
    return pd.DataFrame({"sku_id": [block.split("|")[0]] * n, "slot_id": [int(block.split("|")[1])] * n})


class TestKernels(unittest.TestCase):
    def setUp(self):
        self.df = frame(4)
        self.X = np.array([[-1.0, 0.1], [-0.5, -0.1], [0.5, 0.1], [1.0, -0.1]])
        self.y = np.array([1.0, 1.5, 2.5, 3.0])
        self.q = pd.DataFrame({"sku_id": ["s1"], "slot_id": [1]})
        self.xq = np.array([[0.0, 0.0]])

    def test_nw_manual(self):
        m = KernelNW(10.0, (0, 1)).fit(self.X, self.y, self.df)
        p, d = m.predict(self.xq, self.q)
        w = np.exp(-((self.X - self.xq[0]) ** 2).sum(axis=1) / (2 * 10.0 ** 2))
        self.assertAlmostEqual(p[0], float((w * self.y).sum() / w.sum()), places=10)
        self.assertAlmostEqual(d["ess"][0], float(w.sum() ** 2 / (w * w).sum()), places=10)

    def test_ll_symmetric_intercept(self):
        m = LocalLinear(10.0, (0, 1)).fit(self.X, self.y, self.df)
        p, d = m.predict(self.xq, self.q)
        self.assertEqual(d["fallback"][0], 0)
        self.assertAlmostEqual(p[0], 2.0, places=8)

    def test_ess_identity_equal_weights(self):
        X = np.zeros((4, 2))
        m = KernelNW(0.6, (0, 1)).fit(X, self.y, self.df)
        p, d = m.predict(np.zeros((1, 2)), self.q)
        self.assertAlmostEqual(d["ess"][0], 4.0, places=10)
        self.assertAlmostEqual(p[0], 2.0, places=10)

    def test_empty_block_fallback_global_mean(self):
        m = KernelNW(0.6, (0, 1)).fit(self.X, self.y, self.df)
        q = pd.DataFrame({"sku_id": ["new"], "slot_id": [9]})
        p, d = m.predict(np.zeros((1, 2)), q)
        self.assertEqual(d["fallback"][0], 1)
        self.assertAlmostEqual(p[0], 2.0, places=10)

    def test_rank_deficient_ll_fallback(self):
        X = np.zeros((4, 2))
        m = LocalLinear(1.0, (0, 1)).fit(X, self.y, self.df)
        p, d = m.predict(np.zeros((1, 2)), self.q)
        self.assertEqual(d["fallback"][0], 1)
        self.assertAlmostEqual(p[0], 2.0, places=10)

    def test_deterministic(self):
        m = LocalLinear(1.2, (0, 1)).fit(self.X, self.y, self.df)
        p1 = m.predict(self.xq, self.q, return_diag=False)
        p2 = m.predict(self.xq, self.q, return_diag=False)
        np.testing.assert_array_equal(p1, p2)


class TestNoLeakage(unittest.TestCase):
    def test_encoder_fit_on_train_only(self):
        tr = pd.DataFrame({"store_id": ["a", "a"], "sku_id": ["s", "s"], "category": ["c", "c"],
                           "slot_key": ["1", "1"], "weekday_key": ["1", "1"], "weather": ["sun", "sun"],
                           "list_price": [1.0, 2.0], "discount_rate": [1.0, 0.8],
                           "inventory_start": [5.0, 6.0], "shelf_life_remaining_h": [3.0, 2.0]})
        te = tr.copy()
        te["list_price"] = [100.0, 200.0]
        ohe, sc = fit_encoder(tr)
        Xtr, Xte = transform(tr, ohe, sc), transform(te, ohe, sc)
        self.assertEqual(Xtr.shape[1], Xte.shape[1])
        # scaler statistics are from train; test does not move them
        self.assertAlmostEqual(sc.mean_[0], 1.5)


class TestBootstrap(unittest.TestCase):
    def test_pooled_rows_not_daily_mean(self):
        df = pd.DataFrame({"date": ["d1", "d1", "d2"], "discount_rate": [0.4, 0.4, 0.4],
                           "demand_realized": [10.0, 10.0, 10.0]})
        ll = np.array([12.0, 12.0, 18.0])
        nw = np.array([11.0, 11.0, 11.0])
        # pooled observed delta = (2+2+8)/3 - (1+1+1)/3 = 3
        with tempfile.TemporaryDirectory() as td:
            r = bootstrap_pooled_day(df, ll, nw, "a04", n_boot=20, seed=1, out_dir=td)
        self.assertAlmostEqual(r["observed"]["delta"], 3.0, places=10)
        # daily equal weighting would be mean(2, 8) - 1 = 4, which is wrong
        self.assertNotAlmostEqual(r["observed"]["delta"], 4.0, places=6)
        self.assertEqual(r["observed"]["n_rows"], 3)


class TestConsistency(unittest.TestCase):
    """Guards for the three issues found in the assignment-3 audit."""

    def setUp(self):
        import json
        self.ROOT = Path(__file__).resolve().parents[1]
        self.cfg = json.loads((self.ROOT / "experiments3/results/frozen_config.json").read_text(encoding="utf-8"))

    def test_permutation_uses_discount_column(self):
        import json
        from src3.data import A_CSV, NUM, build_matrices, load, splits
        d = load(A_CSV)
        tr, va, te = splits(d[d.action_valid == 1].copy())
        Xtr, _, _, names = build_matrices(tr, va, te)
        off = Xtr.shape[1] - len(NUM)
        cols = tuple(self.cfg["features"]["kernel_cols"])
        self.assertEqual(cols, (off + 1, off + 2))
        self.assertEqual(names[cols[0]], "discount_rate")
        self.assertEqual(names[cols[1]], "inventory_start")
        src = (self.ROOT / "src3/run_experiments.py").read_text(encoding="utf-8")
        self.assertIn('col = names.index("discount_rate")', src)
        self.assertIn('if col != int(cols[0])', src)
        perm = json.loads((self.ROOT / "experiments3/results/permutation_discount.json").read_text(encoding="utf-8"))
        self.assertEqual(perm["permuted_col"], cols[0])
        self.assertEqual(perm["permuted_feature"], "discount_rate")
        self.assertAlmostEqual(perm["p_resolution"], 1.0 / (1 + perm["n_rep"]), places=12)

    def test_same_bandwidth_ab_reproducible(self):
        p = self.ROOT / "experiments3/results/same_bandwidth_ab.csv"
        if not p.exists():
            self.skipTest("attribution supplement not generated")
        df = pd.read_csv(p, encoding="utf-8-sig")
        for _, g in df.groupby(["data", "h"]):
            self.assertEqual(set(g.model), {"NW", "LL"})
        main = pd.read_csv(self.ROOT / "experiments3/results/main_results.csv",
                           encoding="utf-8-sig").set_index("model")
        nw = df[(df.data == "B") & (df.h == 0.6) & (df.model == "NW")].iloc[0]
        ll = df[(df.data == "B") & (df.h == 1.2) & (df.model == "LL")].iloc[0]
        self.assertAlmostEqual(nw["a04_MAE"], main.loc["NW", "a04_MAE"], places=10)
        self.assertAlmostEqual(nw["overall_MAE"], main.loc["NW", "overall_MAE"], places=10)
        self.assertAlmostEqual(ll["a04_MAE"], main.loc["LL", "a04_MAE"], places=10)
        self.assertAlmostEqual(ll["overall_MAE"], main.loc["LL", "overall_MAE"], places=10)

    def test_code_hash_is_a_record_not_a_gate(self):
        from src3.run_experiments import code_digest, report_code_drift
        cur = code_digest()
        self.assertEqual(len(cur), 64)
        # D4/D9/D10 document post-freeze code changes; the field is a record.
        self.assertNotEqual(cur, self.cfg["code_files_sha256"])
        out = report_code_drift(self.cfg)
        self.assertEqual(out["role"], "record only; not a runtime gate")
        self.assertEqual(out["current"], cur)
        self.assertFalse(out["match"])

    def test_multiseed_assets(self):
        """Ten-seed post-hoc check: verdicts and the pooled h=1.2 effect."""
        import json
        res = self.ROOT / "experiments3/results"
        summary = pd.read_csv(res / "multiseed/summary.csv", encoding="utf-8-sig")
        self.assertEqual(len(summary), 10)
        self.assertEqual(set(summary.verdict), {"not_supported"})
        rate = json.loads((res / "multiseed/pass_rate.json").read_text(encoding="utf-8"))
        self.assertEqual(rate["verdict_counts"], {"not_supported": 10})
        pooled = pd.read_csv(res / "multiseed/fixed_h/pooled_by_h.csv",
                             encoding="utf-8-sig").set_index("h")
        self.assertEqual(int(pooled.loc["h1.2", "n_a04"]), 268)
        self.assertAlmostEqual(pooled.loc["h1.2", "delta"], 0.0334, places=3)
        self.assertGreater(pooled.loc["h1.2", "ci95_hi"], 0)   # 8% gate excluded, not crossed
        self.assertLess(pooled.loc["h1.5", "delta"], 0)

    def test_version_c_result(self):
        """Version C: coverage repaired, verdict unchanged."""
        import json
        d = json.loads((self.ROOT / "experiments3/results/version_c/decision.json").read_text(
            encoding="utf-8"))
        self.assertEqual(d["verdict"], "not_supported")
        self.assertEqual(d["evaluable_skus"], 8)
        self.assertEqual(d["ll_h"], 1.5)
        self.assertFalse(d["primary_pass"])
        gates = json.loads((self.ROOT / "experiments3/results/version_c/c_acceptance_gates.json").read_text(
            encoding="utf-8"))
        self.assertEqual(gates["gates"]["G1_sku_coverage"]["n_skus_with_a04_test"]["value"], 8)
        self.assertEqual(gates["n_test_valid_rows"], 4446)

    def test_permutation_rate_fixed_both_versions(self):
        """D15: discount-rate permutation was rerun for B and C without rewriting verdicts."""
        import json
        res = self.ROOT / "experiments3/results"
        for rel in ("permutation_discount_rate_fixed.json",
                    "version_c/permutation_discount_rate_fixed.json"):
            p = res / rel
            self.assertTrue(p.exists(), rel)
            j = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(j["permuted_column"]["name"], "discount_rate")
            self.assertAlmostEqual(j["p_one_sided"], 1.0 / 201, places=10)


if __name__ == "__main__":
    unittest.main()
