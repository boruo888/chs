# -*- coding: utf-8 -*-
"""特征算子 / 标签 / 股票池掩码 的正确性测试。"""
import unittest
import numpy as np

from chs.data.panel import Panel, universe_mask, rolling_mean_2d
from chs.features import ops as O
from chs.labels import compute_labels, forward_extreme
from chs.config import UniverseRules


def make_panel(T=80, N=6, seed=0):
    rng = np.random.default_rng(seed)
    dates = np.arange(np.datetime64("2025-01-01"), np.datetime64("2025-01-01") + T)
    close = (10 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))).astype(np.float32)
    open_ = close * (1 + rng.normal(0, 0.005, (T, N))).astype(np.float32)
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    vol = rng.uniform(1e5, 1e6, (T, N)).astype(np.float32)
    amt = (vol * close).astype(np.float32)
    valid = np.ones((T, N), dtype=bool)
    idx = np.full((T, 1), 3000.0, dtype=np.float32)
    return Panel(dates=dates, codes=np.array([f"{i:06d}.SZ" for i in range(N)], dtype="U12"),
                 names=np.array([f"股{i}" for i in range(N)], dtype="U16"),
                 boards=np.array(["sz_main"] * N, dtype="U8"),
                 open=open_, high=high.astype(np.float32), low=low.astype(np.float32), close=close,
                 volume=vol, amount=amt, valid=valid,
                 index_codes=np.array(["000300.SH"], dtype="U12"), index_close=idx,
                 real_factor=np.ones(N, dtype=np.float32))


class TestOps(unittest.TestCase):
    def test_shift(self):
        x = np.arange(10, dtype=np.float32).reshape(10, 1)
        s = O.shift(x, 2)
        self.assertTrue(np.isnan(s[0]) and np.isnan(s[1]))
        self.assertEqual(s[2, 0], 0)
        self.assertEqual(s[9, 0], 7)
        f = O.shift(x, -1)
        self.assertEqual(f[0, 0], 1)
        self.assertTrue(np.isnan(f[9, 0]))

    def test_roll_mean_matches_numpy(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(50, 4)).astype(np.float32)
        x[10:15, 2] = np.nan
        got = O.roll_mean(x, 5)
        for t in (5, 12, 30):
            for j in range(4):
                win = x[t - 4:t + 1, j]
                exp = np.nanmean(win) if np.isfinite(win).sum() >= 5 else np.nan
                if np.isnan(exp):
                    self.assertTrue(np.isnan(got[t, j]))
                else:
                    self.assertAlmostEqual(float(got[t, j]), float(exp), places=4)

    def test_roll_std_and_max(self):
        x = np.arange(20, dtype=np.float32).reshape(20, 1)
        s = O.roll_std(x, 5)
        self.assertAlmostEqual(float(s[4, 0]), float(np.std(x[:5, 0])))
        m = O.roll_max(x, 3)
        self.assertEqual(float(m[5, 0]), 5.0)

    def test_ema_constant(self):
        x = np.full((10, 1), 2.0, dtype=np.float32)
        e = O.ema(x, 5)
        self.assertAlmostEqual(float(e[-1, 0]), 2.0, places=4)


class TestLabels(unittest.TestCase):
    def test_forward_extreme(self):
        p = make_panel(T=40, N=2)
        runup, mdd = forward_extreme(p, 10)
        t = 5
        exp_up = p.high[t + 1:t + 11, 0].max() / p.close[t, 0] - 1
        exp_dd = p.low[t + 1:t + 11, 0].min() / p.close[t, 0] - 1
        self.assertAlmostEqual(float(runup[t, 0]), float(exp_up), places=5)
        self.assertAlmostEqual(float(mdd[t, 0]), float(exp_dd), places=5)
        self.assertTrue(np.isnan(runup[-10:, 0]).all())

    def test_excess_is_cross_sectionally_demeaned(self):
        p = make_panel(T=60, N=8)
        # 让所有股票通过池子过滤
        rules = UniverseRules(min_list_days=5, min_amount_20d=1.0, min_price=0.1)
        lab = compute_labels(p)
        t = 30
        ok = lab.mask[t] & np.isfinite(lab.excess[10][t])
        if ok.sum() > 1:
            self.assertAlmostEqual(float(np.mean(lab.excess[10][t][ok])), 0.0, places=5)

    def test_rolling_mean_2d(self):
        x = np.arange(12, dtype=np.float32).reshape(6, 2)
        m = rolling_mean_2d(x, 3)
        self.assertTrue(np.isnan(m[1]).all())
        self.assertAlmostEqual(float(m[2, 0]), 2.0)
        self.assertAlmostEqual(float(m[5, 1]), 9.0)


class TestUniverseMask(unittest.TestCase):
    def test_filters(self):
        p = make_panel(T=150, N=3)
        p.names[1] = "*ST测试"
        m = universe_mask(p, UniverseRules(min_list_days=120, min_amount_20d=0.0, min_price=0.1))
        self.assertFalse(m[100, 0])          # 上市不足 120 日
        self.assertTrue(m[130, 0])
        self.assertFalse(m[130, 1].any())    # ST 被剔除
        p.amount[:, 2] = 0
        m2 = universe_mask(p, UniverseRules(min_list_days=50, min_amount_20d=3e7, min_price=0.1))
        self.assertFalse(m2[130, 2])


if __name__ == "__main__":
    unittest.main()
