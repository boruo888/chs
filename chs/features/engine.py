# -*- coding: utf-8 -*-
"""CHS 特征引擎。

所有特征都是 (T, N) 矩阵上的确定性运算，只使用 t 日收盘及之前的数据。
特征分 7 组：
  G1 趋势动量   G2 价格位置   G3 波动风险   G4 量能资金
  G5 形态微观   G6 相对强弱   G7 市场环境
共 60+ 个，其中「相对强弱」「市场环境」是横截面/制度层面的上下文。

产物：
  data/cache/feature_meta.json   特征元数据（中文名、分组、说明）
  data/cache/features.npy        (S, N, F) float32，只保存 sample_rows 这些交易日
  data/cache/features_index.json sample_rows / sample_dates
  data/cache/market.npz          市场级时间序列（供市场 β 层模型与温度计使用）
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..config import Paths
from ..data.panel import Panel, universe_mask
from . import ops as O

F32 = np.float32
SQRT252 = np.float32(np.sqrt(252.0))
MAX_FEATURES = 96


def _ffill_mask(x: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(x), x, np.nan).astype(F32)


def _cs_mean(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """每个交易日横截面（mask 内）均值，返回 (T,) 数组。"""
    m = mask & np.isfinite(x)
    s = np.where(m, x, 0.0).sum(axis=1, dtype=np.float64)
    n = m.sum(axis=1)
    out = np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(F32)
    return out


def _bcast(v: np.ndarray, N: int) -> np.ndarray:
    return np.repeat(v[:, None], N, axis=1).astype(F32)


def compute_base(panel: Panel) -> dict[str, np.ndarray]:
    """基础价格/收益矩阵，供特征引擎和标签模块复用。"""
    c = panel.close.astype(F32)
    o = panel.open.astype(F32)
    h = panel.high.astype(F32)
    l = panel.low.astype(F32)
    v = panel.volume.astype(F32)
    a = panel.amount.astype(F32)
    pc = O.shift(c, 1)
    r1 = O.logret(c, 1)
    r5 = O.logret(c, 5)
    r20 = O.logret(c, 20)
    r60 = O.logret(c, 60)
    r120 = O.logret(c, 120)
    r240 = O.logret(c, 240)
    return {"c": c, "o": o, "h": h, "l": l, "v": v, "a": a, "pc": pc,
            "r1": r1, "r5": r5, "r20": r20, "r60": r60, "r120": r120, "r240": r240}


def market_series(panel: Panel, mask: np.ndarray, base: dict | None = None) -> dict[str, np.ndarray]:
    """市场级时间序列（T,），供市场 β 层模型、温度计与报表使用。"""
    import pandas as pd

    base = base or compute_base(panel)
    c, h, l, a = base["c"], base["h"], base["l"], base["a"]
    r1, r5, r20 = base["r1"], base["r5"], base["r20"]
    T, N = c.shape

    out: dict[str, np.ndarray] = {}
    mkt_r1 = _cs_mean(r1, mask)
    mkt_r5 = _cs_mean(r5, mask)
    mkt_r20 = _cs_mean(r20, mask)
    out["mkt_ret_1"] = mkt_r1
    out["mkt_ret_5"] = mkt_r5
    out["mkt_ret_20"] = mkt_r20
    s_r1 = pd.Series(mkt_r1.astype(np.float64))
    out["mkt_vol_5"] = (s_r1.rolling(5, min_periods=3).std() * np.sqrt(252)).to_numpy(F32)
    out["mkt_vol_20"] = (s_r1.rolling(20, min_periods=10).std() * np.sqrt(252)).to_numpy(F32)
    out["mkt_vol_ratio_5_20"] = (out["mkt_vol_5"] / np.maximum(out["mkt_vol_20"], 1e-6)).astype(F32)

    ma20 = O.roll_mean(c, 20)
    mcnt = np.maximum(mask.sum(axis=1), 1)
    out["breadth_ma20"] = (((c > ma20) & mask).sum(axis=1) / mcnt).astype(F32)
    m5 = mask & np.isfinite(r5)
    out["breadth_ret5"] = (((r5 > 0) & m5).sum(axis=1) / np.maximum(m5.sum(axis=1), 1)).astype(F32)
    with np.errstate(invalid="ignore"):
        out["disp_ret5"] = np.nanstd(np.where(mask, r5, np.nan), axis=1)
    ok1 = mask & np.isfinite(r1)
    c1 = np.maximum(ok1.sum(axis=1), 1)
    out["limit_up_ratio"] = (((r1 > 0.095) & ok1).sum(axis=1) / c1).astype(F32)
    out["limit_down_ratio"] = (((r1 < -0.095) & ok1).sum(axis=1) / c1).astype(F32)
    total_amt = np.where(mask & np.isfinite(a), a, 0.0).sum(axis=1, dtype=np.float64)
    amt_ma60 = pd.Series(total_amt).rolling(60, min_periods=30).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["mkt_amt_ratio"] = np.log(total_amt / amt_ma60).astype(F32)

    # 指数上下文：沪深300 + 中证1000
    for code, tag in (("000300.SH", "idx300"), ("000852.SH", "idx1000")):
        if code in list(panel.index_codes):
            ic = panel.index_series(code).astype(np.float64)
            s = pd.Series(ic)
            out[f"{tag}_close"] = ic.astype(F32)
            out[f"{tag}_ret_1"] = (np.log(s / s.shift(1))).to_numpy(F32)
            out[f"{tag}_ret_5"] = (np.log(s / s.shift(5))).to_numpy(F32)
            out[f"{tag}_ret_20"] = (np.log(s / s.shift(20))).to_numpy(F32)
            out[f"{tag}_vol_20"] = (np.log(s / s.shift(1)).rolling(20, min_periods=10).std() * np.sqrt(252)).to_numpy(F32)
            out[f"{tag}_dist_ma20"] = (s / s.rolling(20, min_periods=15).mean() - 1).to_numpy(F32)
            out[f"{tag}_dist_ma60"] = (s / s.rolling(60, min_periods=40).mean() - 1).to_numpy(F32)
            ma5 = s.rolling(5).mean()
            ma20s = s.rolling(20).mean()
            out[f"{tag}_ma_align"] = ((ma5 > ma20s).astype(np.float64)).to_numpy(F32)
    return out


# 供股票模型使用的市场上下文列
MARKET_CONTEXT = ["mkt_ret_5", "mkt_ret_20", "mkt_vol_20", "breadth_ma20", "breadth_ret5",
                  "disp_ret5", "limit_up_ratio", "mkt_amt_ratio", "idx300_dist_ma20", "idx300_ret_20"]

# 供市场 β 层模型使用的特征列
MARKET_FEATURES = ["mkt_ret_1", "mkt_ret_5", "mkt_ret_20", "mkt_vol_5", "mkt_vol_20", "mkt_vol_ratio_5_20",
                   "breadth_ma20", "breadth_ret5", "disp_ret5", "limit_up_ratio", "limit_down_ratio",
                   "mkt_amt_ratio", "idx300_ret_5", "idx300_ret_20", "idx300_vol_20",
                   "idx300_dist_ma20", "idx300_dist_ma60", "idx1000_ret_20", "idx1000_dist_ma20"]


def build_feature_grid(panel: Panel, sample_rows: np.ndarray, log=print) -> tuple[np.ndarray, list[dict], dict[str, np.ndarray]]:
    """计算全部特征并在 sample_rows 上取样，返回 (X[S,N,F], meta, market)。

    X 的最后一维顺序与 meta 一致。耗时大头在 rolling max/min 与若干 exp 运算。
    """
    t0 = time.time()
    T, N = panel.T, panel.N
    sample_rows = np.asarray(sample_rows, dtype=np.int64)
    S = len(sample_rows)
    X = np.empty((S, N, MAX_FEATURES), dtype=F32)
    meta: list[dict] = []

    def add(name: str, group: str, zh: str, mat: np.ndarray) -> None:
        j = len(meta)
        if j >= MAX_FEATURES:
            raise RuntimeError("特征数量超过 MAX_FEATURES")
        X[:, :, j] = mat[sample_rows]
        meta.append({"name": name, "group": group, "zh": zh})
        if len(meta) % 10 == 0:
            log(f"[features] {len(meta)} 个特征已计算，用时 {time.time() - t0:.0f}s")

    mask = universe_mask(panel)
    base = compute_base(panel)
    c, o, h, l, v, a, pc = base["c"], base["o"], base["h"], base["l"], base["v"], base["a"], base["pc"]
    r1, r5, r20, r60 = base["r1"], base["r5"], base["r20"], base["r60"]

    ma5 = O.roll_mean(c, 5)
    ma10 = O.roll_mean(c, 10)
    ma20 = O.roll_mean(c, 20)
    ma60 = O.roll_mean(c, 60)
    vol5 = O.roll_std(r1, 5) * SQRT252
    vol20 = O.roll_std(r1, 20) * SQRT252
    vol60 = O.roll_std(r1, 60) * SQRT252
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))

    # ---------------- G1 趋势动量 ----------------
    add("ret_1", "趋势动量", "1日收益", r1)
    add("ret_5", "趋势动量", "5日收益", r5)
    add("ret_20", "趋势动量", "20日收益", r20)
    add("ret_60", "趋势动量", "60日收益", r60)
    add("ret_120", "趋势动量", "120日收益", base["r120"])
    add("mom_12_1", "趋势动量", "12-1月动量(剔除近20日)", (base["r240"] - r20).astype(F32))
    add("bias_5", "趋势动量", "5日均线乖离", O.pct(c, ma5))
    add("bias_20", "趋势动量", "20日均线乖离", O.pct(c, ma20))
    add("bias_60", "趋势动量", "60日均线乖离", O.pct(c, ma60))
    add("ma_align", "趋势动量", "均线多头排列评分",
        (((ma5 > ma10).astype(F32) + (ma10 > ma20).astype(F32) + (ma20 > ma60).astype(F32) - 1.5) / 1.5).astype(F32))
    add("ma20_slope", "趋势动量", "20日均线斜率(5日)", O.pct(ma20, O.shift(ma20, 5)))

    # ---------------- G2 价格位置 ----------------
    lo60 = O.roll_min(c, 60)
    hi60 = O.roll_max(c, 60)
    add("pos_60", "价格位置", "60日价格分位", O.safe_div((c - lo60), (hi60 - lo60)))
    lo120, hi120 = O.roll_min(c, 120), O.roll_max(c, 120)
    add("pos_120", "价格位置", "120日价格分位", O.safe_div((c - lo120), (hi120 - lo120)))
    add("dist_high_60", "价格位置", "距60日最高价距离", O.pct(c, O.roll_max(h, 60)))
    add("dist_low_60", "价格位置", "距60日最低价距离", O.pct(c, O.roll_min(l, 60)))
    add("breakout_20", "价格位置", "相对昨日20日高点突破幅度", O.pct(c, O.roll_max(O.shift(h, 1), 20)))
    add("gap_open_5", "价格位置", "近5日平均跳空幅度", O.roll_mean(O.pct(o, pc), 5))

    # ---------------- G3 波动风险 ----------------
    add("vol_5", "波动风险", "5日年化波动率", vol5)
    add("vol_20", "波动风险", "20日年化波动率", vol20)
    add("vol_60", "波动风险", "60日年化波动率", vol60)
    add("vol_ratio_20_60", "波动风险", "20/60日波动率变化", (vol20 / vol60 - 1).astype(F32))
    add("vol_ratio_5_20", "波动风险", "5/20日波动率变化", (vol5 / vol20 - 1).astype(F32))
    add("atr_14", "波动风险", "14日ATR占收盘价", O.roll_mean(tr, 14) / c)
    hl = np.log(h / l)
    add("parkinson_20", "波动风险", "20日Parkinson波动率",
        (np.sqrt(O.roll_mean(hl * hl, 20) / (4.0 * np.log(2.0))) * SQRT252).astype(F32))
    neg = np.where(r1 < 0, r1, 0.0).astype(F32)
    add("downside_vol_20", "波动风险", "20日下行波动率", (np.sqrt(O.roll_mean(neg * neg, 20)) * SQRT252).astype(F32))
    add("mdd_20", "波动风险", "距20日高点回撤", O.pct(c, O.roll_max(c, 20)))
    range_ = (h - l) / c
    add("range_5_20", "波动风险", "5/20日振幅比", O.safe_div(O.roll_mean(range_, 5), O.roll_mean(range_, 20)))

    # ---------------- G4 量能资金 ----------------
    amt20 = O.roll_mean(a, 20)
    add("log_amt_20", "量能资金", "20日均成交额(log)", np.log(np.maximum(amt20, 1.0)).astype(F32))
    add("amt_ratio_5_20", "量能资金", "5/20日成交额比(log)", np.log(np.maximum(O.roll_mean(a, 5), 1.0) / np.maximum(amt20, 1.0)).astype(F32))
    add("amt_ratio_1_5", "量能资金", "当日/5日成交额比(log)", np.log(np.maximum(a, 1.0) / np.maximum(O.roll_mean(a, 5), 1.0)).astype(F32))
    amihud = O.roll_mean(np.abs(r1) / np.maximum(a, 1.0), 20)
    add("amihud_20", "量能资金", "Amihud非流动性(log)", np.log(np.maximum(amihud * 1e10, 1e-6)).astype(F32))
    add("pv_corr_20", "量能资金", "量价相关性(20日)", O.rolling_corr(r1, O.logret(v, 1), 20))
    add("obv_20", "量能资金", "OBV能量潮占比(20日)", O.roll_sum(np.sign(r1) * v, 20) / np.maximum(O.roll_sum(v, 20), 1.0))
    tp = (h + l + c) / 3.0
    mf = tp * v
    up_mf = O.roll_sum(np.where(tp > O.shift(tp, 1), mf, 0.0).astype(F32), 14)
    dn_mf = O.roll_sum(np.where(tp < O.shift(tp, 1), mf, 0.0).astype(F32), 14)
    mfi = 100.0 * up_mf / np.maximum(up_mf + dn_mf, 1.0)
    add("mfi_14", "量能资金", "资金流量指标MFI(14)", ((mfi - 50.0) / 50.0).astype(F32))
    clv = O.safe_div((c - l) - (h - c), (h - l))
    add("cmf_20", "量能资金", "Chaikin资金流(20日)", O.roll_sum(clv * v, 20) / np.maximum(O.roll_sum(v, 20), 1.0))
    vwap5 = O.roll_sum(c * v, 5) / np.maximum(O.roll_sum(v, 5), 1.0)
    add("vwap_gap_5", "量能资金", "相对5日量价均价溢价", O.pct(c, vwap5))

    # ---------------- G5 形态微观 ----------------
    loc = O.safe_div(c - l, h - l)
    add("close_loc_5", "形态微观", "5日收盘位置均值", O.roll_mean(loc, 5))
    add("upper_shadow_5", "形态微观", "5日上影线占比", O.roll_mean(O.safe_div(h - np.maximum(o, c), h - l), 5))
    add("lower_shadow_5", "形态微观", "5日下影线占比", O.roll_mean(O.safe_div(np.minimum(o, c) - l, h - l), 5))
    up = (r1 > 0).astype(F32)
    dn = (r1 < 0).astype(F32)
    # 连涨/连跌：滚动内全为 True 的最长后缀，用简单累加近似（5 日内全涨概率）
    add("consec_up", "形态微观", "近5日连涨强度", O.roll_sum(up, 5) / 5.0)
    add("consec_down", "形态微观", "近5日连跌强度", -O.roll_sum(dn, 5) / 5.0)
    sd20 = O.roll_std(c, 20)
    bbw = 4.0 * sd20 / ma20
    add("bb_width_20", "形态微观", "布林带宽度(20日)", bbw)
    add("bb_pos_20", "形态微观", "布林带位置(20日)", O.safe_div(c - (ma20 - 2.0 * sd20), 4.0 * sd20))
    gain = O.roll_mean(np.where(r1 > 0, r1, 0.0).astype(F32), 14)
    loss = O.roll_mean(np.where(r1 < 0, -r1, 0.0).astype(F32), 14)
    rsi = 100.0 * gain / np.maximum(gain + loss, 1e-9)
    add("rsi_14", "形态微观", "RSI(14)标准化", ((rsi - 50.0) / 50.0).astype(F32))
    ema12 = O.ema(c, 12)
    ema26 = O.ema(c, 26)
    dif = ema12 - ema26
    dea = O.ema(dif, 9)
    add("macd_hist", "形态微观", "MACD柱占价格比", ((dif - dea) / c).astype(F32))
    hh14, ll14 = O.roll_max(h, 14), O.roll_min(l, 14)
    add("willr_14", "形态微观", "威廉指标(14)", (O.safe_div(hh14 - c, hh14 - ll14) - 0.5).astype(F32))
    add("squeeze", "形态微观", "布林带相对120日收窄度", (bbw / np.maximum(O.roll_mean(bbw, 120), 1e-6) - 1).astype(F32))
    add("limit_up_20", "形态微观", "20日涨停占比", O.roll_mean((r1 > 0.095).astype(F32), 20))
    add("limit_down_20", "形态微观", "20日跌停占比", O.roll_mean((r1 < -0.095).astype(F32), 20))
    add("max_ret_20", "形态微观", "20日单日最大涨幅", O.roll_max(r1, 20))
    add("min_ret_20", "形态微观", "20日单日最大跌幅", O.roll_min(r1, 20))
    add("up_days_20", "形态微观", "20日上涨天数占比", O.roll_mean(up, 20))
    m1 = O.roll_mean(r1, 20)
    m2 = O.roll_mean(r1 * r1, 20)
    m3 = O.roll_mean(r1 * r1 * r1, 20)
    sd1 = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
    skew = (m3 - 3.0 * m1 * m2 + 2.0 * m1 * m1 * m1) / np.maximum(sd1 ** 3, 1e-9)
    add("skew_20", "形态微观", "20日收益偏度", np.clip(skew, -5.0, 5.0))

    # ---------------- G6 相对强弱（横截面） ----------------
    for nm, mat in (("rel_ret_5", r5), ("rel_ret_20", r20), ("rel_ret_60", r60)):
        mu = _cs_mean(mat, mask)
        add(nm, "相对强弱", {"rel_ret_5": "5日超额(对等权全市场)", "rel_ret_20": "20日超额(对等权全市场)",
                           "rel_ret_60": "60日超额(对等权全市场)"}[nm],
            (mat - mu[:, None]).astype(F32))
    # 波动率相对水平
    mu_v = _cs_mean(vol20, mask)
    add("rel_vol_20", "相对强弱", "20日波动率相对全市场", (vol20 - mu_v[:, None]).astype(F32))

    # ---------------- G7 市场环境（广播） ----------------
    mkt = market_series(panel, mask, base)
    for nm in MARKET_CONTEXT:
        if nm in mkt:
            add(nm, "市场环境", f"市场:{nm}", _bcast(mkt[nm], N))

    # 清理尾部未用空间（拷贝一份连续的）
    F = len(meta)
    X = np.ascontiguousarray(X[:, :, :F])
    log(f"[features] 完成: {F} 个特征 × {S} 个取样日 × {N} 只股票，用时 {time.time() - t0:.0f}s")
    return X, meta, mkt


def select_sample_rows(panel: Panel, weekly_start: str = "2018-01-01", daily_start: str = "2023-12-01",
                       weekly_step: int = 5) -> np.ndarray:
    """取样日：2018 起每 5 个交易日取一天（训练用）+ daily_start 之后全部交易日（验证/校准/测试）。"""
    T = panel.T
    start_w = int(np.searchsorted(panel.dates, np.datetime64(weekly_start)))
    start_d = int(np.searchsorted(panel.dates, np.datetime64(daily_start)))
    weekly = np.arange(start_w, T, weekly_step)
    daily = np.arange(start_d, T)
    # 保证最后一天一定在内
    rows = np.unique(np.concatenate([weekly, daily, [T - 1]]))
    return rows[rows < T]


def build_and_cache(panel: Panel, paths: Paths, sample_rows: np.ndarray | None = None, log=print) -> dict:
    sample_rows = select_sample_rows(panel) if sample_rows is None else np.asarray(sample_rows)
    X, meta, mkt = build_feature_grid(panel, sample_rows, log=log)
    np.save(paths.cache / "features.npy", X)
    (paths.cache / "feature_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (paths.cache / "features_index.json").write_text(json.dumps({
        "sample_rows": [int(r) for r in sample_rows],
        "sample_dates": [str(panel.dates[r]) for r in sample_rows],
        "shape": list(X.shape),
    }, ensure_ascii=False), encoding="utf-8")
    # 市场时间序列
    keys = sorted(mkt.keys())
    np.savez(paths.cache / "market.npz", dates=panel.dates.astype("datetime64[D]"),
             **{k: np.asarray(mkt[k], dtype=F32) for k in keys})
    (paths.cache / "market_fields.json").write_text(json.dumps(keys, ensure_ascii=False), encoding="utf-8")
    return {"shape": list(X.shape), "n_features": len(meta)}
