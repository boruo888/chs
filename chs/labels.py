# -*- coding: utf-8 -*-
"""标签构造：未来 10 个交易日（及路径锚点 1/3/5 日）的收益、超额、极值。

口径（全部为 t 日收盘后可知）：
  fwd_ret_h[t, i]  = close[t+h] / close[t] - 1
  mkt_fwd_h[t]     = 当日可交易股票池内 fwd_ret_h 的等权均值
  excess_h[t, i]   = fwd_ret_h[t, i] - mkt_fwd_h[t]           （α 层目标）
  runup_10[t, i]   = max(high[t+1..t+10]) / close[t] - 1      （10日内最大上攻）
  mdd_10[t, i]     = min(low[t+1..t+10]) / close[t] - 1       （10日内最大回撤，≤0）

不使用任何未来信息之外的量；标签只在训练/评估时用到，特征里不含标签。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data.panel import Panel, universe_mask
from .features.engine import compute_base

F32 = np.float32
HORIZONS = (1, 3, 5, 10)


def _cs_mean_masked(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ok = mask & np.isfinite(x)
    s = np.where(ok, x, 0.0).sum(axis=1, dtype=np.float64)
    n = ok.sum(axis=1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(F32)


def forward_extreme(panel: Panel, window: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """未来 window 日内的最大上攻 / 最大回撤（相对 t 日收盘）。"""
    h = panel.high.astype(F32)
    l = panel.low.astype(F32)
    c = panel.close.astype(F32)
    T, N = c.shape
    runup = np.full((T, N), np.nan, dtype=F32)
    mdd = np.full((T, N), np.nan, dtype=F32)
    if T <= window:
        return runup, mdd
    wh = np.lib.stride_tricks.sliding_window_view(h, window, axis=0)[1:]  # w[t] = high[t+1 .. t+window]
    wl = np.lib.stride_tricks.sliding_window_view(l, window, axis=0)[1:]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        runup[:T - window] = (np.nanmax(wh, axis=2) / c[:T - window] - 1.0).astype(F32)
        mdd[:T - window] = (np.nanmin(wl, axis=2) / c[:T - window] - 1.0).astype(F32)
    return runup, mdd


@dataclass
class Labels:
    fwd: dict[int, np.ndarray]        # h -> (T,N) 绝对收益
    excess: dict[int, np.ndarray]     # h -> (T,N) 相对等权全市场超额
    mkt_fwd: dict[int, np.ndarray]    # h -> (T,) 等权市场远期收益
    runup_10: np.ndarray              # (T,N)
    mdd_10: np.ndarray                # (T,N) ≤0
    mask: np.ndarray                  # (T,N) 当日可交易池

    @property
    def y10(self) -> np.ndarray:
        return self.fwd[10]

    @property
    def ex10(self) -> np.ndarray:
        return self.excess[10]


def compute_labels(panel: Panel, horizons: tuple[int, ...] = HORIZONS) -> Labels:
    mask = universe_mask(panel)
    base = compute_base(panel)
    c = base["c"]
    T, N = c.shape
    fwd: dict[int, np.ndarray] = {}
    excess: dict[int, np.ndarray] = {}
    mkt_fwd: dict[int, np.ndarray] = {}
    for h in horizons:
        f = np.full((T, N), np.nan, dtype=F32)
        if h < T:
            with np.errstate(divide="ignore", invalid="ignore"):
                f[:T - h] = (c[h:] / c[:T - h] - 1.0).astype(F32)
        f[~np.isfinite(f)] = np.nan
        mf = _cs_mean_masked(f, mask)
        ex = (f - mf[:, None]).astype(F32)
        fwd[h] = f
        mkt_fwd[h] = mf
        excess[h] = ex
    runup, mdd = forward_extreme(panel, 10)
    return Labels(fwd=fwd, excess=excess, mkt_fwd=mkt_fwd, runup_10=runup, mdd_10=mdd, mask=mask)
