# -*- coding: utf-8 -*-
"""面板构建：把 data/raw/daily 下逐只股票的 parquet 对齐成 (交易日 × 股票) 的矩阵。

产物 data/cache/panel.npz 采用「矩阵对齐」而不是逐只文件：
  * dates   (T,)      交易日（datetime64[D]）
  * codes   (N,)      股票代码，如 000001.SZ
  * names   (N,)      证券简称（最新）
  * boards  (N,)      板块：sh_main / sz_main / cyb / kcb
  * open/high/low/close/volume/amount  (T, N) float32，缺失为 NaN
  * valid   (T, N)    bool，当日有有效行情
  * index_codes (K,) / index_close (T, K) float32，基准与风格指数收盘价

对齐后的矩阵可以直接按列做向量化特征计算（见 chs/features/engine.py），
比逐只股票循环快一个数量级。
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Paths, UniverseRules

FIELDS = ("open", "high", "low", "close", "volume", "amount")


@dataclass
class Panel:
    dates: np.ndarray            # (T,) datetime64[D]
    codes: np.ndarray            # (N,) <U12
    names: np.ndarray            # (N,) <U16
    boards: np.ndarray           # (N,) <U8
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    amount: np.ndarray
    valid: np.ndarray
    index_codes: np.ndarray      # (K,) <U12
    index_close: np.ndarray      # (T, K) float32
    real_factor: np.ndarray      # (N,) float32：真实价 = 复权价 × real_factor

    @property
    def real_close(self) -> np.ndarray:
        return (self.close * self.real_factor[None, :]).astype(np.float32)

    @property
    def T(self) -> int:
        return len(self.dates)

    @property
    def N(self) -> int:
        return len(self.codes)

    @property
    def date_str(self) -> np.ndarray:
        return np.array([str(d) for d in self.dates])

    def index_series(self, code: str) -> np.ndarray:
        idx = list(self.index_codes).index(code)
        return self.index_close[:, idx]

    def slice_dates(self, start: str | None = None, end: str | None = None) -> tuple[int, int]:
        """返回 [lo, hi) 日期位置。"""
        lo = 0 if start is None else int(np.searchsorted(self.dates, np.datetime64(start)))
        hi = self.T if end is None else int(np.searchsorted(self.dates, np.datetime64(end), side="right"))
        return lo, hi


def _read_one(path: Path) -> tuple[str, np.ndarray, dict[str, np.ndarray]]:
    df = pd.read_parquet(path)
    dates = df["date"].to_numpy().astype("datetime64[D]")
    arrs = {f: df[f].to_numpy(dtype=np.float32, copy=True) for f in FIELDS}
    return path.stem, dates, arrs


def build_panel(paths: Paths, rules: UniverseRules | None = None, out_path: Path | None = None,
                workers: int = 16) -> Path:
    """读取 raw_daily 并生成 panel.npz。返回输出路径。"""
    rules = rules or UniverseRules()
    rules.exclude_bj = True  # 面板主池永远不含北交所（30% 涨跌幅、流动性弱）
    meta = json.loads(paths.raw_meta.read_text(encoding="utf-8"))
    code_meta = {s["code"]: s for s in meta["stocks"]}
    index_meta = {s["code"]: s for s in meta["indices"]}

    files = sorted(paths.raw_daily.glob("*.parquet"))
    stock_files = []
    index_files = {}
    for f in files:
        code = f.stem
        if code in index_meta and code not in code_meta:
            index_files[code] = f
            continue
        if code not in code_meta:
            continue
        board = code_meta[code]["board"]
        if rules.exclude_bj and board == "bj":
            continue
        stock_files.append(f)

    if not stock_files:
        raise RuntimeError("data/raw/daily 为空，请先准备日线数据并运行 `python -m chs import --src <数据目录或文件>`")

    # 交易日历：以基准指数为主，若缺失则取全部股票日期并集
    calendar = None
    for pref in ("000300.SH", "000001.SH"):
        if pref in index_files:
            cal_df = pd.read_parquet(index_files[pref], columns=["date"])
            calendar = np.unique(cal_df["date"].to_numpy().astype("datetime64[D]"))
            break

    # 并发读取
    results: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for code, dates, arrs in ex.map(_read_one, stock_files):
            results[code] = (dates, arrs)

    if calendar is None:
        calendar = np.unique(np.concatenate([v[0] for v in results.values()]))

    codes = np.array([f.stem for f in stock_files], dtype="U12")
    N, T = len(codes), len(calendar)
    names = np.array([code_meta.get(c, {}).get("name", c)[:15] for c in codes], dtype="U16")
    boards = np.array([code_meta.get(c, {}).get("board", "other") for c in codes], dtype="U8")

    panel_arrays = {f: np.full((T, N), np.nan, dtype=np.float32) for f in FIELDS}
    valid = np.zeros((T, N), dtype=bool)
    for j, code in enumerate(codes):
        dates, arrs = results[code]
        ti = np.searchsorted(calendar, dates)
        ok = (ti < T) & (calendar[np.clip(ti, 0, T - 1)] == dates)
        ti = ti[ok]
        if len(ti) == 0:
            continue
        for f in FIELDS:
            panel_arrays[f][ti, j] = arrs[f][ok]
        valid[ti, j] = np.isfinite(arrs["close"][ok]) & (arrs["close"][ok] > 0)

    # 指数矩阵
    icodes = [c for c in ("000001.SH", "000300.SH", "000852.SH", "000905.SH", "000016.SH", "399001.SZ", "399006.SZ")
              if c in index_files]
    index_close = np.full((T, len(icodes)), np.nan, dtype=np.float32)
    for k, code in enumerate(icodes):
        df = pd.read_parquet(index_files[code], columns=["date", "close"])
        d = df["date"].to_numpy().astype("datetime64[D]")
        ti = np.searchsorted(calendar, d)
        ok = (ti < T) & (calendar[np.clip(ti, 0, T - 1)] == d)
        index_close[ti[ok], k] = df["close"].to_numpy(dtype=np.float32)[ok]

    # 真实价格折算系数（复权价 → 真实价）：用最新真实收盘价 / 最新复权收盘价
    real_map: dict[str, float] = {}
    real_path = paths.raw_daily.parent / "real_close.json"
    if real_path.exists():
        real_map = json.loads(real_path.read_text(encoding="utf-8"))
    real_factor = np.ones(N, dtype=np.float32)
    for j, code in enumerate(codes):
        rc = real_map.get(code)
        if rc:
            col = panel_arrays["close"][:, j]
            ok = np.isfinite(col) & (col > 0)
            if ok.any():
                last = float(col[np.flatnonzero(ok)[-1]])
                if last > 0 and rc > 0:
                    real_factor[j] = rc / last

    out_path = out_path or (paths.cache / "panel.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        dates=calendar, codes=codes, names=names, boards=boards,
        index_codes=np.array(icodes, dtype="U12"), index_close=index_close,
        valid=valid, real_factor=real_factor, **panel_arrays,
    )
    meta_out = {
        "built_from": str(paths.raw_daily),
        "T": T, "N": N, "K": len(icodes),
        "start": str(calendar[0]), "end": str(calendar[-1]),
        "stocks": int(valid.any(axis=0).sum()),
        "last_day_stocks": int(valid[-1].sum()),
    }
    (paths.cache / "panel_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out_path


def load_panel(path: Path | str | None = None, paths: Paths | None = None, mmap: bool = True) -> Panel:
    paths = paths or Paths()
    path = Path(path) if path else paths.cache / "panel.npz"
    z = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
    return Panel(
        dates=np.asarray(z["dates"]), codes=np.asarray(z["codes"]), names=np.asarray(z["names"]),
        boards=np.asarray(z["boards"]),
        open=np.asarray(z["open"]), high=np.asarray(z["high"]), low=np.asarray(z["low"]),
        close=np.asarray(z["close"]), volume=np.asarray(z["volume"]), amount=np.asarray(z["amount"]),
        valid=np.asarray(z["valid"]),
        index_codes=np.asarray(z["index_codes"]), index_close=np.asarray(z["index_close"]),
        real_factor=np.asarray(z["real_factor"]) if "real_factor" in z.files else np.ones(len(z["codes"]), dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# 股票池：每日可交易截面掩码（只用当日之前的信息）
# ---------------------------------------------------------------------------

def rolling_mean_2d(x: np.ndarray, w: int, min_periods: int | None = None) -> np.ndarray:
    """沿时间轴滚动均值，返回与 x 同形状的 float32 数组（不足窗口为 NaN）。"""
    min_periods = w if min_periods is None else min_periods
    ok = np.isfinite(x)
    xf = np.where(ok, x, 0.0).astype(np.float64)
    cs = np.cumsum(xf, axis=0)
    cn = np.cumsum(ok.astype(np.float32), axis=0)
    s = cs.copy()
    n = cn.copy()
    s[w:] -= cs[:-w]
    n[w:] -= cn[:-w]
    out = (s / np.maximum(n, 1.0)).astype(np.float32)
    out[n < min_periods] = np.nan
    return out


def universe_mask(panel: Panel, rules: UniverseRules | None = None) -> np.ndarray:
    """(T, N) bool：每日可进入模型/回测的股票池。"""
    rules = rules or UniverseRules()
    valid = panel.valid
    listed = np.cumsum(valid.astype(np.int32), axis=0)
    amount20 = rolling_mean_2d(panel.amount, 20, min_periods=15)
    price = panel.close * panel.real_factor[None, :]
    mask = valid & (listed >= rules.min_list_days) & (amount20 >= rules.min_amount_20d) \
        & (price >= rules.min_price)
    if rules.exclude_st:
        bad_names = np.array([("ST" in n.upper()) or ("退" in n) for n in panel.names])
        mask &= ~bad_names[None, :]
    if rules.exclude_bj:
        mask &= (panel.boards != "bj")[None, :]
    return mask
