# -*- coding: utf-8 -*-
"""评估指标：RankIC / AUC / 方向准确率 / 分位覆盖 / 分位损失 / top 分位超额。"""
from __future__ import annotations

import numpy as np

F32 = np.float32


def _group_bounds(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(t, kind="stable")
    ts = t[order]
    uniq, starts = np.unique(ts, return_index=True)
    ends = np.r_[starts[1:], len(ts)]
    return order, starts, ends


def _rank_1d(x: np.ndarray) -> np.ndarray:
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=np.float64)
    r[o] = np.arange(len(x), dtype=np.float64)
    return r


def daily_rank_ic(pred: np.ndarray, y: np.ndarray, t: np.ndarray, min_n: int = 50) -> np.ndarray:
    """每个交易日的 Spearman 秩相关，返回按日期升序的数组。"""
    order, starts, ends = _group_bounds(t)
    pred, y = pred[order], y[order]
    ics = []
    for a, b in zip(starts, ends):
        if b - a < min_n:
            continue
        p, yy = pred[a:b], y[a:b]
        ok = np.isfinite(p) & np.isfinite(yy)
        if ok.sum() < min_n:
            continue
        p, yy = p[ok], yy[ok]
        rp, ry = _rank_1d(p), _rank_1d(yy)
        if np.std(rp) == 0 or np.std(ry) == 0:
            continue
        ics.append(float(np.corrcoef(rp, ry)[0, 1]))
    return np.asarray(ics)


def ic_summary(pred: np.ndarray, y: np.ndarray, t: np.ndarray) -> dict:
    ics = daily_rank_ic(pred, y, t)
    if len(ics) == 0:
        return {"rank_ic": float("nan"), "ic_std": float("nan"), "icir": float("nan"),
                "ic_pos_ratio": float("nan"), "n_days": 0}
    mean = float(ics.mean())
    std = float(ics.std(ddof=1)) if len(ics) > 1 else float("nan")
    return {"rank_ic": mean, "ic_std": std,
            "icir": mean / std if std and std > 0 else float("nan"),
            "ic_pos_ratio": float((ics > 0).mean()), "n_days": int(len(ics))}


def auc_overall(p: np.ndarray, y_bin: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(p) & np.isfinite(y_bin)
    if ok.sum() == 0 or len(np.unique(y_bin[ok])) < 2:
        return float("nan")
    return float(roc_auc_score((y_bin[ok] > 0.5).astype(int), p[ok]))


def direction_accuracy(p: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(p) & np.isfinite(y)
    if ok.sum() == 0:
        return float("nan")
    return float(((p[ok] > 0.5) == (y[ok] > 0)).mean())


def decile_spread(score: np.ndarray, y: np.ndarray, t: np.ndarray, q: float = 0.1) -> dict:
    """每日按 score 分 q 最高 / 最低组，计算 (top - bottom) 与 (top - all) 的平均收益。"""
    order, starts, ends = _group_bounds(t)
    score, y = score[order], y[order]
    longs, shorts, tops = [], [], []
    for a, b in zip(starts, ends):
        if b - a < 100:
            continue
        s, yy = score[a:b], y[a:b]
        ok = np.isfinite(s) & np.isfinite(yy)
        if ok.sum() < 100:
            continue
        s, yy = s[ok], yy[ok]
        k = max(int(len(s) * q), 1)
        idx = np.argsort(s)
        top = yy[idx[-k:]].mean()
        bot = yy[idx[:k]].mean()
        longs.append(top)
        shorts.append(bot)
        tops.append(top - yy.mean())
    return {"top_mean": float(np.mean(longs)) if longs else float("nan"),
            "bottom_mean": float(np.mean(shorts)) if shorts else float("nan"),
            "long_short": float(np.mean(longs) - np.mean(shorts)) if longs else float("nan"),
            "top_excess": float(np.mean(tops)) if tops else float("nan"),
            "n_days": len(longs)}


def summarize_band(y: np.ndarray, q10: np.ndarray, q25: np.ndarray, q50: np.ndarray,
                   q75: np.ndarray, q90: np.ndarray) -> dict:
    """分位区间覆盖与分位损失。"""
    from ..models.calibrate import coverage, pinball
    ok = np.isfinite(y)
    out = {
        "cov_50": coverage(y, q25, q75),
        "cov_80": coverage(y, q10, q90),
        "width_80": float(np.nanmean(q90[ok] - q10[ok])),
        "pinball_10": pinball(y, q10, 0.10),
        "pinball_25": pinball(y, q25, 0.25),
        "pinball_50": pinball(y, q50, 0.50),
        "pinball_75": pinball(y, q75, 0.75),
        "pinball_90": pinball(y, q90, 0.90),
        "pinball_mean": float(np.mean([pinball(y, q, a) for q, a in
                                       ((q10, .1), (q25, .25), (q50, .5), (q75, .75), (q90, .9))])),
        "median_bias": float(np.nanmean(q50[ok] - y[ok])),
    }
    return {k: float(v) for k, v in out.items()}
