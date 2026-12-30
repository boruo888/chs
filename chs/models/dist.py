# -*- coding: utf-8 -*-
"""把「市场 β 分布」与「个股 α 分布」合成绝对收益分布。

两层各自用 5 个分位点 [0.1, 0.25, 0.5, 0.75, 0.9] 描述：
  1. 先线性插值（尾部按端点斜率外推）到 19 个等概率分位网格 p = 0.05..0.95；
  2. 假设 β 与 α 独立（α 是横截面去均值后的超额，二者在设计上近似正交），
     取 19×19 个等权组合求和，得到绝对收益的 361 点离散分布；
  3. 由该分布读出中位数、80% 区间、上涨概率、大涨/大跌概率。

这是「β+α 两层十日前瞻」的合成步骤，完全确定性、无采样噪声。
"""
from __future__ import annotations

import numpy as np

F32 = np.float32
Q_PROBS = np.array([0.10, 0.25, 0.50, 0.75, 0.90], dtype=np.float64)
GRID = np.round(np.linspace(0.05, 0.95, 19), 4)   # 19 个分位点


def q_to_grid(q: np.ndarray) -> np.ndarray:
    """q: (..., 5) → (..., 19)，按概率网格插值，保证单调不减。"""
    q = np.sort(np.asarray(q, dtype=np.float64), axis=-1)
    g = GRID
    out = np.empty(q.shape[:-1] + (g.size,), dtype=np.float64)
    left = g < Q_PROBS[0]
    right = g > Q_PROBS[-1]
    slope_l = (q[..., 1:2] - q[..., 0:1]) / (Q_PROBS[1] - Q_PROBS[0])
    slope_r = (q[..., 4:5] - q[..., 3:4]) / (Q_PROBS[4] - Q_PROBS[3])
    out[..., left] = q[..., 0:1] - (Q_PROBS[0] - g[left]) * slope_l
    out[..., right] = q[..., 4:5] + (g[right] - Q_PROBS[-1]) * slope_r
    for j in range(1, 5):
        seg = (g >= Q_PROBS[j - 1]) & (g <= Q_PROBS[j])
        w = (g[seg] - Q_PROBS[j - 1]) / (Q_PROBS[j] - Q_PROBS[j - 1])
        out[..., seg] = q[..., j - 1:j] * (1 - w) + q[..., j:j + 1] * w
    out = np.maximum.accumulate(out, axis=-1)
    return out


def combine(mkt_q: np.ndarray, ex_q: np.ndarray,
            thresholds: tuple[float, float] = (0.05, -0.05)) -> dict[str, np.ndarray]:
    """合成绝对收益分布。

    mkt_q: (5,) 市场 β 分位；ex_q: (N, 5) 个股 α 分位。
    返回 dict：
      q10/q25/q50/q75/q90: (N,)
      p_up, p_big_up, p_big_down: (N,)
    """
    mg = q_to_grid(np.asarray(mkt_q, dtype=np.float64))           # (19,)
    eg = q_to_grid(np.asarray(ex_q, dtype=np.float64))            # (N, 19)
    sums = (eg[:, :, None] + mg[None, None, :]).reshape(eg.shape[0], -1)   # (N, 361)
    qs = np.quantile(sums, Q_PROBS, axis=1).T                      # (N, 5)
    hi_t, lo_t = thresholds
    return {
        "q10": qs[:, 0].astype(F32), "q25": qs[:, 1].astype(F32), "q50": qs[:, 2].astype(F32),
        "q75": qs[:, 3].astype(F32), "q90": qs[:, 4].astype(F32),
        "p_up": (sums > 0).mean(axis=1).astype(F32),
        "p_big_up": (sums > hi_t).mean(axis=1).astype(F32),
        "p_big_down": (sums < lo_t).mean(axis=1).astype(F32),
    }
