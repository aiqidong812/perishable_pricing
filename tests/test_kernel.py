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


if __name__ == "__main__":
    unittest.main()
