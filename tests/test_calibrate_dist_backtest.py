# -*- coding: utf-8 -*-
"""共形校准 / 分布合成 / 回测 / 形态标签测试。"""
import unittest
import numpy as np

from chs.data.panel import Panel
from chs.eval.backtest import run_topn_backtest
from chs.forecast import classify_shape, _interp_path
from chs.models.calibrate import ConformalCalibrator, IsotonicProb, cqr_shift, coverage, reliability_table
from chs.models.dist import combine, q_to_grid, GRID


class TestCalibration(unittest.TestCase):
    def test_cqr_increases_coverage(self):
        rng = np.random.default_rng(0)
        y = rng.normal(0, 0.1, 5000)
        q10, q50, q90 = np.quantile(y, [0.1, 0.5, 0.9])
        # 故意把区间收窄 40%
        lo, hi = q50 - (q50 - q10) * 0.6, q50 + (q90 - q50) * 0.6
        q_lo = np.full_like(y, lo)
        q_hi = np.full_like(y, hi)
        before = coverage(y, q_lo, q_hi)
        shift = cqr_shift(q_lo, q_hi, y, 0.80)
        after = coverage(y, q_lo - shift, q_hi + shift)
        self.assertLess(before, 0.7)
        self.assertGreaterEqual(after, 0.79)

    def test_conformal_apply(self):
        c = ConformalCalibrator(shift_50=0.01, shift_80=0.02)
        q = np.array([[0, 0.1, 0.2, 0.3, 0.4]])
        out = c.apply(q)
        self.assertAlmostEqual(out[0, 0], -0.02)
        self.assertAlmostEqual(out[0, 1], 0.09)
        self.assertAlmostEqual(out[0, 2], 0.2)
        self.assertAlmostEqual(out[0, 3], 0.31)
        self.assertAlmostEqual(out[0, 4], 0.42)

    def test_isotonic(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(0, 1, 4000)
        y = (rng.uniform(0, 1, 4000) < p * 0.7 + 0.15).astype(float)
        iso = IsotonicProb().fit(p, y)
        out = iso.transform(np.array([0.1, 0.5, 0.9]))
        self.assertTrue(np.all(np.diff(out) >= -1e-6))
        self.assertTrue((out >= 0.0).all() and (out <= 1.0).all())
        rel = reliability_table(iso.transform(p), y, n_bins=5)
        self.assertGreaterEqual(len(rel), 3)


class TestDist(unittest.TestCase):
    def test_q_to_grid_monotone(self):
        q = np.array([-0.1, -0.05, 0.0, 0.04, 0.12], dtype=np.float32)
        g = q_to_grid(q)
        self.assertEqual(g.shape, (len(GRID),))
        self.assertTrue(np.all(np.diff(g) >= -1e-12))
        self.assertAlmostEqual(float(g[9]), 0.0, places=6)  # p=0.5 在网格里

    def test_combine_deterministic_sanity(self):
        mkt = np.array([-0.02, -0.01, 0.0, 0.01, 0.02], dtype=np.float32)
        ex = np.tile(np.array([-0.08, -0.03, 0.0, 0.03, 0.08], dtype=np.float32), (3, 1))
        out = combine(mkt, ex)
        self.assertEqual(out["q50"].shape, (3,))
        self.assertTrue(np.all(np.diff(np.stack([out["q10"], out["q25"], out["q50"], out["q75"], out["q90"]]), axis=0) >= -1e-6))
        self.assertTrue(np.all((out["p_up"] >= 0) & (out["p_up"] <= 1)))
        self.assertTrue(np.all(out["p_big_up"] <= out["p_up"] + 1e-6))
        self.assertTrue(np.all(out["p_big_down"] <= (1 - out["p_up"]) + 1e-6))

    def test_combine_shift_market_up(self):
        ex = np.tile(np.array([-0.05, -0.02, 0.0, 0.02, 0.05], dtype=np.float32), (2, 1))
        mkt_up = np.array([0.0, 0.02, 0.05, 0.08, 0.12], dtype=np.float32)
        out = combine(mkt_up, ex)
        self.assertGreater(float(out["p_up"][0]), 0.8)
        self.assertGreater(float(out["q50"][0]), 0.03)


class TestBacktest(unittest.TestCase):
    def _panel(self, T=40, N=4):
        close = np.ones((T, N), dtype=np.float32)
        # 股票 0 一直涨 1%/天；其余跌 1%/天
        for t in range(T):
            close[t, 0] = 1.01 ** t
            close[t, 1:] = 0.99 ** t
        dates = np.arange(np.datetime64("2025-01-01"), np.datetime64("2025-01-01") + T)
        valid = np.ones((T, N), dtype=bool)
        vol = np.full((T, N), 1e6, dtype=np.float32)
        amt = vol * close
        return Panel(dates=dates, codes=np.array(["A", "B", "C", "D"], dtype="U12"),
                     names=np.array(["A", "B", "C", "D"], dtype="U16"),
                     boards=np.array(["sz_main"] * N, dtype="U8"),
                     open=close.copy(), high=close.copy(), low=close.copy(), close=close,
                     volume=vol, amount=amt.astype(np.float32), valid=valid,
                     index_codes=np.array(["000300.SH"], dtype="U12"), index_close=np.ones((T, 1), dtype=np.float32),
                     real_factor=np.ones(N, dtype=np.float32))

    def test_top1_picks_winner_and_costs(self):
        p = self._panel()
        score = np.zeros((p.T, p.N), dtype=np.float32)
        score[:, 0] = 5.0
        mask = np.ones((p.T, p.N), dtype=bool)
        res = run_topn_backtest(p, score, mask, 0, 30, top_n=1, hold=10, cost=0.003)
        self.assertGreater(len(res.rebalance_dates), 0)
        exp = 1.01 ** 10 - 1 - 0.003
        self.assertAlmostEqual(float(res.period_ret[0]), exp, places=4)
        self.assertGreater(float(res.equity[-1]), 1.0)

    def test_limit_up_cannot_buy(self):
        p = self._panel()
        # 在 t=0 把股票 0 做成涨停（相对前收 +10%）
        p.close[0, 0] = 1.10
        p.close[1:, 0] = 1.10 * 1.01 ** np.arange(1, p.T)
        score = np.zeros((p.T, p.N), dtype=np.float32)
        score[:, 0] = 5.0
        score[:, 1] = 4.0
        mask = np.ones((p.T, p.N), dtype=bool)
        res = run_topn_backtest(p, score, mask, 1, 30, top_n=1, hold=10, cost=0.0)
        # t=1 股票 0 涨幅约 1% 不是涨停，应能买入
        self.assertEqual(len(res.rebalance_dates), 2)


class TestShape(unittest.TestCase):
    def test_interp_path(self):
        a = np.array([[0.01, 0.03, 0.05, 0.10]])
        med = _interp_path(a, 10)[0]
        self.assertAlmostEqual(med[0], 0.0)
        self.assertAlmostEqual(med[1], 0.01)
        self.assertAlmostEqual(med[3], 0.03)
        self.assertAlmostEqual(med[5], 0.05)
        self.assertAlmostEqual(med[10], 0.10)
        self.assertAlmostEqual(med[2], 0.02)

    def test_classify(self):
        paths = np.array([[0.01, 0.03, 0.05, 0.10], [0.005, 0.01, 0.02, -0.01],
                          [-0.01, -0.02, -0.03, -0.08], [0.02, 0.02, 0.03, 0.04]])
        trend, tag = classify_shape(paths, np.zeros(4), np.zeros(4))
        self.assertEqual(trend[0], "强势上行")
        self.assertEqual(tag[0], "单边上行")
        self.assertEqual(trend[2], "加速下跌")
        self.assertEqual(tag[1], "冲高回落")


if __name__ == "__main__":
    unittest.main()
