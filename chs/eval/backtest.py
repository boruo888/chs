# -*- coding: utf-8 -*-
"""10 日调仓的 A 股 T+1 回测（只用于评估信号，不构成投资建议）。

规则：
  * 每 10 个交易日调仓一次（非重叠窗口），在调仓日收盘按综合得分取前 top_n 只（等权）；
  * 调仓日涨停（主板 ≥9.5%、创业板/科创板 ≥19.5%）或停牌（成交量 0）的股票买不进，跳过；
  * 持有 10 个交易日后卖出；若卖出日跌停/停牌，顺延到下一个可卖日（最多 8 天）；
  * 成本按双边 0.30% 计（佣金 0.025%×2 + 印花税 0.05% + 滑点 0.10%×2，近似）；
  * 对照基准：① 当日可交易池等权持有 10 日（无成本）② 沪深300 同期涨跌。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

F32 = np.float32


@dataclass
class BacktestResult:
    rebalance_dates: list[str]
    equity: np.ndarray
    bench_ew: np.ndarray
    bench_csi: np.ndarray
    period_ret: np.ndarray
    bench_ew_ret: np.ndarray
    bench_csi_ret: np.ndarray
    metrics: dict
    top_n: int
    hold: int
    cost: float


def _max_drawdown(eq: np.ndarray) -> float:
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    return float(dd.min()) if len(dd) else float("nan")


def _metrics(eq: np.ndarray, period: np.ndarray, bench: np.ndarray, bench_ret: np.ndarray,
             hold: int) -> dict:
    n = len(period)
    if n == 0:
        return {}
    total = float(eq[-1] - 1.0)
    years = n * hold / 252.0
    ann = (1.0 + total) ** (1.0 / max(years, 1e-6)) - 1.0 if total > -1 else -1.0
    ann_vol = float(np.std(period, ddof=1) * np.sqrt(252.0 / hold)) if n > 1 else float("nan")
    b_total = float(bench[-1] - 1.0)
    b_ann = (1.0 + b_total) ** (1.0 / max(years, 1e-6)) - 1.0 if b_total > -1 else -1.0
    excess = period - bench_ret
    ir = float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(252.0 / hold)) if n > 1 and np.std(excess, ddof=1) > 0 else float("nan")
    return {
        "n_periods": n,
        "total_return": total,
        "annual_return": float(ann),
        "annual_vol": ann_vol,
        "sharpe": float(ann / ann_vol) if ann_vol and ann_vol > 0 else float("nan"),
        "max_drawdown": _max_drawdown(eq),
        "win_rate": float((period > 0).mean()),
        "bench_ew_total": b_total,
        "bench_ew_annual": float(b_ann),
        "excess_total": float(total - b_total),
        "excess_annual": float(ann - b_ann),
        "information_ratio": ir,
        "avg_period_return": float(np.mean(period)),
    }


def run_topn_backtest(panel, score_grid: np.ndarray, mask: np.ndarray,
                      t_start: int, t_end: int, top_n: int = 30, hold: int = 10,
                      cost: float = 0.003, max_delay: int = 8) -> BacktestResult:
    """score_grid: (T, N) 综合得分，NaN 表示不可选。窗口 [t_start, t_end) 内调仓。"""
    close = panel.close.astype(np.float64)
    vol = panel.volume
    T, N = close.shape
    valid = panel.valid

    board = np.asarray(panel.boards)
    thr = np.where(np.isin(board, ["cyb", "kcb"]), 0.20, 0.10).astype(np.float64)
    prev_c = np.full_like(close, np.nan)
    prev_c[1:] = close[:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        r_prev = close / prev_c - 1.0
    limit_up = r_prev >= (thr[None, :] - 0.005)
    limit_down = r_prev <= -(thr[None, :] - 0.005)

    idx_codes = list(panel.index_codes)
    csi = panel.index_series("000300.SH").astype(np.float64) if "000300.SH" in idx_codes else None

    t = t_start
    dates, period_ret, bench_ew_ret, bench_csi_ret = [], [], [], []
    while t + hold < t_end and t + hold < T:
        s = score_grid[t]
        elig = np.isfinite(s) & mask[t] & valid[t] & (vol[t] > 0) & (~limit_up[t])
        cols = np.flatnonzero(elig)
        if cols.size < top_n:
            t += hold
            continue
        pick = cols[np.argsort(-s[cols])[:top_n]]
        rets = []
        for j in pick:
            exit_t = t + hold
            steps = 0
            while exit_t < T - 1 and steps < max_delay:
                if valid[exit_t, j] and vol[exit_t, j] > 0 and not limit_down[exit_t, j]:
                    break
                exit_t += 1
                steps += 1
            if exit_t >= T or not np.isfinite(close[exit_t, j]) or close[t, j] <= 0:
                continue
            rets.append(close[exit_t, j] / close[t, j] - 1.0)
        if len(rets) < max(top_n // 2, 1):
            t += hold
            continue
        # 基准：当日可交易池等权 10 日收益
        fwd = close[min(t + hold, T - 1)] / close[t] - 1.0
        bm_mask = mask[t] & np.isfinite(fwd) & (vol[t] > 0)
        b_ew = float(np.nanmean(fwd[bm_mask])) if bm_mask.any() else float("nan")
        b_csi = float(csi[t + hold] / csi[t] - 1.0) if csi is not None and np.isfinite(csi[t]) and np.isfinite(csi[t + hold]) else float("nan")
        dates.append(str(panel.dates[t]))
        period_ret.append(float(np.mean(rets)) - cost)
        bench_ew_ret.append(b_ew)
        bench_csi_ret.append(b_csi)
        t += hold

    period_ret = np.asarray(period_ret, dtype=np.float64)
    bench_ew_ret = np.asarray(bench_ew_ret, dtype=np.float64)
    bench_csi_ret = np.asarray(bench_csi_ret, dtype=np.float64)
    eq = np.cumprod(1.0 + np.nan_to_num(period_ret))
    eq_ew = np.cumprod(1.0 + np.nan_to_num(bench_ew_ret))
    eq_csi = np.cumprod(1.0 + np.nan_to_num(bench_csi_ret))
    m = _metrics(eq, period_ret, eq_ew, bench_ew_ret, hold)
    return BacktestResult(
        rebalance_dates=dates, equity=eq, bench_ew=eq_ew, bench_csi=eq_csi,
        period_ret=period_ret, bench_ew_ret=bench_ew_ret, bench_csi_ret=bench_csi_ret,
        metrics=m, top_n=top_n, hold=hold, cost=cost,
    )
