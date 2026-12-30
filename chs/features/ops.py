# -*- coding: utf-8 -*-
"""特征引擎的底层矩阵算子（沿时间轴，作用在 (T, N) 面板上）。

所有函数都遵循同一约定：输入 (T, N) float32 数组，输出同形状 float32；
缺失值用 NaN 表示，滚动窗口按「有效样本数」判断 min_periods。
"""
from __future__ import annotations

import warnings

import numpy as np

F32 = np.float32
EPS = 1e-12


def shift(x: np.ndarray, k: int) -> np.ndarray:
    """shift(x, k)[t] = x[t-k]；k>0 向过去取，k<0 向未来取；越界为 NaN。"""
    out = np.full(x.shape, np.nan, dtype=F32)
    if k == 0:
        out[:] = x
    elif k > 0:
        if k < x.shape[0]:
            out[k:] = x[:-k]
    else:
        k = -k
        if k < x.shape[0]:
            out[:-k] = x[k:]
    return out


def _ring(arr: np.ndarray, w: int) -> np.ndarray:
    """把前缀和数组变成「最近 w 个元素之和」。"""
    out = arr.copy()
    out[w:] = arr[w:] - arr[:-w]
    return out


def roll_sum(x: np.ndarray, w: int, min_periods: int | None = None) -> np.ndarray:
    min_periods = w if min_periods is None else min_periods
    ok = np.isfinite(x)
    cs = np.cumsum(np.where(ok, x, 0.0).astype(np.float64), axis=0)
    cn = np.cumsum(ok.astype(np.float32), axis=0)
    s = _ring(cs, w)
    n = _ring(cn, w)
    out = s.astype(F32)
    out[n < min_periods] = np.nan
    return out


def roll_mean(x: np.ndarray, w: int, min_periods: int | None = None) -> np.ndarray:
    min_periods = w if min_periods is None else min_periods
    ok = np.isfinite(x)
    cs = np.cumsum(np.where(ok, x, 0.0).astype(np.float64), axis=0)
    cn = np.cumsum(ok.astype(np.float32), axis=0)
    s = _ring(cs, w)
    n = _ring(cn, w)
    out = (s / np.maximum(n, 1.0)).astype(F32)
    out[n < min_periods] = np.nan
    return out


def roll_std(x: np.ndarray, w: int, min_periods: int | None = None) -> np.ndarray:
    min_periods = w if min_periods is None else min_periods
    ok = np.isfinite(x)
    xf = np.where(ok, x, 0.0)
    cs = np.cumsum(xf.astype(np.float64), axis=0)
    c2 = np.cumsum((xf * xf).astype(np.float64), axis=0)
    cn = np.cumsum(ok.astype(np.float32), axis=0)
    s, s2, n = _ring(cs, w), _ring(c2, w), _ring(cn, w)
    nn = np.maximum(n, 1.0)
    var = s2 / nn - (s / nn) ** 2
    np.maximum(var, 0.0, out=var)
    out = np.sqrt(var).astype(F32)
    out[n < min_periods] = np.nan
    return out


def roll_max(x: np.ndarray, w: int) -> np.ndarray:
    """过去 w 日（含当日）最大值。"""
    out = np.full(x.shape, np.nan, dtype=F32)
    if w <= 1:
        return x.astype(F32, copy=True)
    win = np.lib.stride_tricks.sliding_window_view(x, w, axis=0)  # (T-w+1, N, w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        m = np.nanmax(win, axis=2)
    out[w - 1:] = m
    return out


def roll_min(x: np.ndarray, w: int) -> np.ndarray:
    out = np.full(x.shape, np.nan, dtype=F32)
    if w <= 1:
        return x.astype(F32, copy=True)
    win = np.lib.stride_tricks.sliding_window_view(x, w, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        m = np.nanmin(win, axis=2)
    out[w - 1:] = m
    return out


def ema(x: np.ndarray, span: int) -> np.ndarray:
    """指数移动平均（缺失值沿用上一有效值）。"""
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(x, dtype=F32)
    prev = np.full(x.shape[1], np.nan, dtype=F32)
    for t in range(x.shape[0]):
        cur = x[t]
        ok = np.isfinite(cur)
        prev = np.where(ok, np.where(np.isfinite(prev), alpha * cur + (1 - alpha) * prev, cur), prev)
        out[t] = prev
    return out


def pct(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b - 1，避免除零。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a / np.where(np.abs(b) < EPS, np.nan, b) - 1.0).astype(F32)
    return out


def logret(c: np.ndarray, k: int) -> np.ndarray:
    prev = shift(c, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(c / prev).astype(F32)
    out[~np.isfinite(out)] = np.nan
    return out


def safe_div(a: np.ndarray, b: np.ndarray, fill: float = np.nan) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a / np.where(np.abs(b) < EPS, np.nan, b)).astype(F32)
    out[~np.isfinite(out)] = fill
    return out


def rolling_corr(x: np.ndarray, y: np.ndarray, w: int, min_periods: int | None = None) -> np.ndarray:
    min_periods = w if min_periods is None else min_periods
    both = np.isfinite(x) & np.isfinite(y)
    xf = np.where(both, x, np.nan)
    yf = np.where(both, y, np.nan)
    mx = roll_mean(xf, w, min_periods)
    my = roll_mean(yf, w, min_periods)
    xy = roll_mean(xf * yf, w, min_periods)
    vx = roll_mean(xf * xf, w, min_periods) - mx * mx
    vy = roll_mean(yf * yf, w, min_periods) - my * my
    cov = xy - mx * my
    den = np.sqrt(np.maximum(vx, 0) * np.maximum(vy, 0))
    out = (cov / np.where(den < EPS, np.nan, den)).astype(F32)
    out = np.clip(out, -1.0, 1.0)
    return out
