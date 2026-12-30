# -*- coding: utf-8 -*-
"""可解释性：LightGBM 的 TreeSHAP 贡献 + 全局增益重要性，映射为中文特征名。"""
from __future__ import annotations

import numpy as np

F32 = np.float32


def shap_matrix(booster, X: np.ndarray) -> np.ndarray:
    """(M, F+1) 的 pred_contrib 矩阵；最后一列是基准值（base value）。"""
    return np.asarray(booster.predict(X, pred_contrib=True))


def top_drivers(booster, X: np.ndarray, meta: list[dict], k: int = 3,
                exclude_groups: set[str] | None = None) -> list[list[dict]]:
    """对 X 的每一行给出贡献绝对值最大的 k 个特征。贡献单位与目标一致（收益小数）。

    exclude_groups: 例如 {"市场环境"}——把全市场共用的上下文特征排除在「个股驱动」之外。
    """
    contrib = shap_matrix(booster, X)
    keep = np.array([m["group"] not in (exclude_groups or set()) for m in meta])
    out: list[list[dict]] = []
    for i in range(contrib.shape[0]):
        c = contrib[i, :-1].copy()
        c[~keep] = 0.0
        idx = np.argsort(-np.abs(c))[:k]
        row = []
        for j in idx:
            row.append({
                "name": meta[j]["name"],
                "zh": meta[j]["zh"],
                "group": meta[j]["group"],
                "contrib": float(c[j]),
                "value": float(X[i, j]) if np.isfinite(X[i, j]) else None,
            })
        out.append(row)
    return out


def format_drivers(drivers: list[dict]) -> str:
    parts = []
    for d in drivers:
        parts.append(f"{d['zh']} {d['contrib'] * 100:+.2f}%")
    return "；".join(parts)


def global_importance(booster, meta: list[dict], top: int = 25,
                      exclude_groups: set[str] | None = None) -> list[dict]:
    """增益重要性 Top N；可按特征组排除（如全市场共用的「市场环境」）。"""
    gain = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
    total = gain.sum()
    if total <= 0:
        return []
    keep = np.array([m["group"] not in (exclude_groups or set()) for m in meta])
    idx = np.flatnonzero(keep)
    order = idx[np.argsort(-gain[idx])][:top]
    return [{"name": meta[j]["name"], "zh": meta[j]["zh"], "group": meta[j]["group"],
             "gain": float(gain[j] / total)} for j in order]


def group_gain_share(booster, meta: list[dict]) -> dict[str, float]:
    """各特征组的增益占比（用于报告解释制度特征的权重）。"""
    gain = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
    total = gain.sum()
    out: dict[str, float] = {}
    if total <= 0:
        return out
    for g in sorted({m["group"] for m in meta}):
        mask = np.array([m["group"] == g for m in meta])
        out[g] = float(gain[mask].sum() / total)
    return out
