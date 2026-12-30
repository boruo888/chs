# -*- coding: utf-8 -*-
"""校准层：共形分位校准（CQR）+ 保序概率校准（Isotonic）。

为什么需要：
  * 树模型的分位回归在分布漂移后会「带宽失真」——名义 80% 区间实际只覆盖 60%；
  * 共形预测（split conformal）只用一段独立的校准期（valid），对每个区间
    计算不符分位数 s = max(q_lo - y, y - q_hi)，再平移 [q_lo - s, q_hi + s]，
    在可交换假设下给出有限样本边际覆盖 ≥ 1-α 的保证；
  * 方向概率用 Isotonic 回归把「原始分数」映射到「历史命中率」，消除过度自信。
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

F32 = np.float32


# ---------------------------------------------------------------------------
# 共形分位校准 (CQR)
# ---------------------------------------------------------------------------

def cqr_shift(q_lo: np.ndarray, q_hi: np.ndarray, y: np.ndarray, coverage: float) -> float:
    """计算 additive conformal 平移量（越大越保守）。返回 ≥0。"""
    q_lo = np.asarray(q_lo, dtype=np.float64)
    q_hi = np.asarray(q_hi, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(q_lo) & np.isfinite(q_hi) & np.isfinite(y)
    n = int(ok.sum())
    if n < 50:
        return 0.0
    scores = np.maximum(q_lo[ok] - y[ok], y[ok] - q_hi[ok])
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(max(0.0, np.quantile(scores, level, method="higher")))


@dataclass
class ConformalCalibrator:
    """对一组分位（[0.1, 0.25, 0.5, 0.75, 0.9]）做 50% / 80% 两个区间的共形校准。"""
    shift_50: float = 0.0   # 对 q25/q75 的平移
    shift_80: float = 0.0   # 对 q10/q90 的平移
    coverage_50_nominal: float = 0.50
    coverage_80_nominal: float = 0.80
    n_calib: int = 0

    def calibrate(self, y: np.ndarray, q10: np.ndarray, q25: np.ndarray,
                  q75: np.ndarray, q90: np.ndarray) -> "ConformalCalibrator":
        self.shift_50 = cqr_shift(q25, q75, y, 0.50)
        self.shift_80 = cqr_shift(q10, q90, y, 0.80)
        self.n_calib = int(np.isfinite(y).sum())
        return self

    def apply(self, q: np.ndarray) -> np.ndarray:
        """q: (..., 5) 顺序 [0.1,0.25,0.5,0.75,0.9] → 校准后的分位矩阵。"""
        out = np.array(q, dtype=F32, copy=True)
        out[..., 0] -= self.shift_80
        out[..., 1] -= self.shift_50
        out[..., 3] += self.shift_50
        out[..., 4] += self.shift_80
        return out

    def to_dict(self) -> dict:
        return {"shift_50": self.shift_50, "shift_80": self.shift_80,
                "coverage_50_nominal": self.coverage_50_nominal,
                "coverage_80_nominal": self.coverage_80_nominal, "n_calib": self.n_calib}

    @classmethod
    def from_dict(cls, d: dict) -> "ConformalCalibrator":
        return cls(**{k: d[k] for k in ("shift_50", "shift_80", "coverage_50_nominal",
                                        "coverage_80_nominal", "n_calib") if k in d})


# ---------------------------------------------------------------------------
# 概率校准
# ---------------------------------------------------------------------------

class IsotonicProb:
    """保序回归概率校准：p_raw → 历史命中率。"""

    def __init__(self, p_min: float = 0.01, p_max: float = 0.99):
        self.p_min = p_min
        self.p_max = p_max
        self._iso = None

    def fit(self, p_raw: np.ndarray, y: np.ndarray) -> "IsotonicProb":
        from sklearn.isotonic import IsotonicRegression
        p = np.asarray(p_raw, dtype=np.float64)
        yy = np.asarray(y, dtype=np.float64)
        ok = np.isfinite(p) & np.isfinite(yy)
        # 训练段 y 是 0/1（或 float），统一二值化
        yy = (yy[ok] > 0.5).astype(np.float64)
        p = p[ok]
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
        self._iso.fit(p, yy)
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        p = np.asarray(p_raw, dtype=np.float64)
        if self._iso is None:
            return np.clip(p, self.p_min, self.p_max).astype(F32)
        out = self._iso.predict(np.clip(p, 0.0, 1.0))
        return np.clip(out, self.p_min, self.p_max).astype(F32)

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "IsotonicProb":
        with open(path, "rb") as f:
            return pickle.load(f)


def reliability_table(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    """可靠性分箱：每箱 [预测均值, 实际频率, 样本数]。"""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], (y[ok] > 0.5)
    if p.size == 0:
        return []
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    rows = []
    for i in range(n_bins):
        m = (p > edges[i]) & (p <= edges[i + 1])
        if m.sum() == 0:
            continue
        rows.append({"p_mean": float(p[m].mean()), "freq": float(y[m].mean()), "n": int(m.sum())})
    return rows


def brier(p: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(p) & np.isfinite(y)
    return float(np.mean((p[ok] - (y[ok] > 0.5)) ** 2)) if ok.any() else float("nan")


def coverage(y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(q_lo) & np.isfinite(q_hi)
    if not ok.any():
        return float("nan")
    return float(np.mean((y[ok] >= q_lo[ok]) & (y[ok] <= q_hi[ok])))


def pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    y = np.asarray(y, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(q)
    d = y[ok] - q[ok]
    return float(np.mean(np.maximum(alpha * d, (alpha - 1.0) * d)))
