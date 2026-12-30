# -*- coding: utf-8 -*-
"""数据集装配：把特征网格、标签、股票池掩码按时间切分成训练/验证/测试表。

  * 训练表用「每 5 个交易日」取样（周频），验证/测试表用「每日」；
  * 所有标签都在 t 日收盘后可见，切分时在训练段尾部留出 10 日 embargo；
  * 每条样本带 (sample_row, stock_col, trade_day_pos) 三元组，预测可还原到 (T, N) 网格。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Paths, Settings, SETTINGS
from .data.panel import Panel, load_panel
from .labels import Labels, compute_labels

F32 = np.float32


@dataclass
class Bundle:
    panel: Panel
    X: np.ndarray                 # (S, N, F) 只读/memmap
    meta: list[dict]              # 特征元数据
    sample_rows: np.ndarray       # (S,) 对应 panel 的交易日下标
    labels: Labels
    market: dict[str, np.ndarray]
    weekly_phase: int             # 周频取样相位（trading-day index % 5）
    feature_names: list[str]

    @property
    def S(self) -> int:
        return int(self.X.shape[0])

    @property
    def N(self) -> int:
        return int(self.X.shape[1])

    @property
    def F_dim(self) -> int:
        return int(self.X.shape[2])


def load_bundle(paths: Paths | None = None, settings: Settings | None = None,
                with_labels: bool = True) -> Bundle:
    settings = settings or SETTINGS
    paths = paths or settings.paths
    panel = load_panel(paths=paths, mmap=True)
    X = np.load(paths.cache / "features.npy", mmap_mode="r")
    meta = json.loads((paths.cache / "feature_meta.json").read_text(encoding="utf-8"))
    idx = json.loads((paths.cache / "features_index.json").read_text(encoding="utf-8"))
    sample_rows = np.asarray(idx["sample_rows"], dtype=np.int64)
    market_npz = np.load(paths.cache / "market.npz")
    market = {k: np.asarray(market_npz[k]) for k in market_npz.files if k != "dates"}
    labels = compute_labels(panel) if with_labels else None

    start_w = int(np.searchsorted(panel.dates, np.datetime64("2018-01-01")))
    weekly_phase = start_w % 5
    return Bundle(panel=panel, X=X, meta=meta, sample_rows=sample_rows, labels=labels,  # type: ignore[arg-type]
                  market=market, weekly_phase=weekly_phase, feature_names=[m["name"] for m in meta])


def select_rows(bundle: Bundle, start: str, end: str, weekly: bool = False) -> np.ndarray:
    """返回 [start, end] 内取样行的 S 下标。

    weekly=True 时只保留 (trading_day - phase) % 5 == 0 的日期（每 5 个交易日一笔）。
    """
    sr = bundle.sample_rows
    dates = bundle.panel.dates
    lo = int(np.searchsorted(dates, np.datetime64(start)))
    hi = int(np.searchsorted(dates, np.datetime64(end), side="right"))
    rows = np.flatnonzero((sr >= lo) & (sr < hi))
    if weekly:
        t = sr[rows]
        rows = rows[((t - bundle.weekly_phase) % 5) == 0]
    return rows


@dataclass
class Frame:
    X: np.ndarray          # (M, F) float32
    s_idx: np.ndarray      # (M,) feature-grid 行号
    cols: np.ndarray       # (M,) 股票列号
    t_pos: np.ndarray      # (M,) 交易日位置
    y: dict[str, np.ndarray]   # 目标字典

    def __len__(self) -> int:
        return len(self.s_idx)


def gather_frame(bundle: Bundle, rows: np.ndarray, targets: dict[str, np.ndarray],
                 clip: dict[str, tuple[float, float]] | None = None,
                 extra_mask: np.ndarray | None = None, verbose: bool = True,
                 tag: str = "") -> Frame:
    """按取样行收集训练/评估表。

    targets: 名称 → (T, N) 目标矩阵；只在「当日可交易池 & 目标非 NaN」处取样。
    extra_mask: 可选的 (T, N) 额外掩码（例如只保留有超额标签的样本）。
    """
    clip = clip or {}
    labels = bundle.labels
    sample_rows = bundle.sample_rows
    X = bundle.X
    xs, sis, cs, ts = [], [], [], []
    names = list(targets.keys())
    ys = {k: [] for k in names}
    for si in rows:
        si = int(si)
        t = int(sample_rows[si])
        m = labels.mask[t] & np.isfinite(targets[names[0]][t])
        for k in names[1:]:
            m &= np.isfinite(targets[k][t])
        if extra_mask is not None:
            m &= extra_mask[t]
        cols = np.flatnonzero(m)
        if cols.size == 0:
            continue
        xs.append(np.asarray(X[si, cols, :], dtype=F32))
        sis.append(np.full(cols.size, si, dtype=np.int32))
        cs.append(cols.astype(np.int32))
        ts.append(np.full(cols.size, t, dtype=np.int32))
        for k in names:
            v = targets[k][t, cols].astype(F32)
            if k in clip:
                lo_c, hi_c = clip[k]
                v = np.clip(v, lo_c, hi_c)
            ys[k].append(v)
    if not xs:
        raise RuntimeError(f"gather_frame: 没有可用样本 ({tag})")
    out = Frame(X=np.concatenate(xs, axis=0), s_idx=np.concatenate(sis), cols=np.concatenate(cs),
                t_pos=np.concatenate(ts), y={k: np.concatenate(v) for k, v in ys.items()})
    if verbose:
        print(f"[data] {tag}: {len(out):,} 行 × {out.X.shape[1]} 特征, 日期数 {len(rows)}", flush=True)
    return out


def predict_rows(bundle: Bundle, rows: np.ndarray, predict_fn, verbose: bool = True, tag: str = "") -> np.ndarray:
    """对若干取样行逐日预测，返回 (len(rows), N) float32（不在池内为 NaN）。

    predict_fn(X_day[M, F]) -> (M, K) 或 (M,) ；K>1 时返回 (len(rows), N, K)。
    """
    sample_rows = bundle.sample_rows
    mask = bundle.labels.mask
    N = bundle.N
    out = None
    for i, si in enumerate(rows):
        si = int(si)
        t = int(sample_rows[si])
        cols = np.flatnonzero(mask[t])
        Xd = np.asarray(bundle.X[si, cols, :], dtype=F32)
        pred = np.asarray(predict_fn(Xd))
        if out is None:
            shape = (len(rows), N) if pred.ndim == 1 else (len(rows), N, pred.shape[1])
            out = np.full(shape, np.nan, dtype=F32)
        if pred.ndim == 1:
            out[i, cols] = pred
        else:
            out[i, cols, :] = pred
    if verbose:
        print(f"[predict] {tag}: {len(rows)} 个交易日", flush=True)
    assert out is not None
    return out
