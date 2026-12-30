# -*- coding: utf-8 -*-
"""最新交易日的 10 日走势预测：把 α 层、β 层、共形校准、分布合成、形态标签、驱动因子拼起来。

产物：
  outputs/predictions_YYYYMMDD.csv   全市场（可交易池）预测明细
  outputs/top30_YYYYMMDD.csv         综合得分前 30
  outputs/forecast_YYYYMMDD.json     市场温度计 + 关键参数（供其他系统读取）
返回 dict 供报告生成使用。
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SETTINGS, Settings
from .dataset import Bundle
from .explain import format_drivers, global_importance, top_drivers
from .models.calibrate import ConformalCalibrator, IsotonicProb
from .models.dist import combine, q_to_grid
from .models.gbdt import QUANTILES, STOCK_SPECS, load_booster
from .models.market_model import predict_market_at
from .models.seqnet import SEQ_LEN, cs_rank_day, gather_sequences, predict_chsnet

F32 = np.float32
PCT = 100.0


def _rank_pct(v: np.ndarray) -> np.ndarray:
    """单日横截面百分位 [0,100]，NaN→50。"""
    v = np.asarray(v, dtype=np.float64)
    out = np.full(len(v), 50.0, dtype=np.float64)
    ok = np.isfinite(v)
    if ok.sum() <= 1:
        return out
    o = np.argsort(v[ok], kind="stable")
    r = np.empty(ok.sum(), dtype=np.float64)
    r[o] = np.arange(ok.sum())
    out[ok] = r / max(ok.sum() - 1, 1) * 100.0
    return out


def classify_shape(path4: np.ndarray, q10: np.ndarray, q90: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """由中位路径 [1日,3日,5日,10日] 与 10 日区间给出 (趋势档, 路径型)。"""
    m1, m3, m5, m10 = path4[:, 0], path4[:, 1], path4[:, 2], path4[:, 3]
    trend = np.full(len(m10), "震荡偏强", dtype=object)   # 默认 0 ≤ m10 < 2%
    trend[(m10 >= 0.02)] = "稳步上行"
    trend[(m10 >= 0.06)] = "强势上行"
    trend[(m10 < 0.0)] = "震荡偏弱"
    trend[(m10 <= -0.02)] = "弱势下行"
    trend[(m10 <= -0.06)] = "加速下跌"
    tag = np.full(len(m10), "区间震荡", dtype=object)
    tag[(m5 - m10) >= 0.015] = "冲高回落"
    tag[(m3 < -0.01) & ((m10 - m3) >= 0.02)] = "探底回升"
    tag[(tag == "区间震荡") & (m1 < 0) & (m5 < 0) & ((m10 - m5) >= 0.015)] = "尾段拉升"
    tag[(tag == "区间震荡") & (m1 > 0.002) & (m3 >= m1) & (m5 >= m3) & (m10 >= m5)] = "单边上行"
    tag[(tag == "区间震荡") & (m1 < -0.002) & (m3 <= m1) & (m5 <= m3) & (m10 <= m5)] = "单边下行"
    tag[(tag == "区间震荡") & (np.abs(m10) >= 0.02)] = "波动上行"
    return trend, tag


def _interp_path(anchors: np.ndarray, h: int = 10) -> np.ndarray:
    """anchors: (N, 4) 在 [1,3,5,10] 的累计收益；插值成 h+1 点（0 点为 0）。"""
    hs = np.array([0, 1, 3, 5, 10], dtype=np.float64)
    xs = np.arange(0, h + 1, dtype=np.float64)
    out = np.zeros((anchors.shape[0], h + 1), dtype=np.float64)
    for j in range(anchors.shape[0]):
        ys = np.concatenate([[0.0], anchors[j]])
        out[j] = np.interp(xs, hs, ys)
    return out


def build_forecast(bundle: Bundle, fold_dir: Path | str | None = None,
                   settings: Settings | None = None, mask: np.ndarray | None = None,
                   log=print) -> dict:
    settings = settings or SETTINGS
    fold_dir = Path(fold_dir) if fold_dir else settings.paths.models / "live"
    paths = settings.paths
    calib = json.loads((fold_dir / "calib.json").read_text(encoding="utf-8"))
    conf_g = ConformalCalibrator.from_dict(calib["conf_g"])
    conf_nn = ConformalCalibrator.from_dict(calib["conf_nn"]) if calib.get("conf_nn") else None
    conf_ens = ConformalCalibrator.from_dict(calib["conf_ens"])
    w_g, w_n = float(calib["w_g"]), float(calib["w_n"])
    mdd_shift50, mdd_shift90 = float(calib["mdd_shift50"]), float(calib["mdd_shift90"])
    with open(fold_dir / "iso_g.pkl", "rb") as f:
        iso_g = pickle.load(f)
    with open(fold_dir / "iso_ens.pkl", "rb") as f:
        iso_ens = pickle.load(f)
    iso_nn = None
    if (fold_dir / "iso_nn.pkl").exists():
        with open(fold_dir / "iso_nn.pkl", "rb") as f:
            iso_nn = pickle.load(f)

    panel = bundle.panel
    T = panel.T
    t = T - 1
    assert int(bundle.sample_rows[-1]) == t, "特征缓存未覆盖最新交易日，请先重建特征"
    si = len(bundle.sample_rows) - 1   # 特征网格行号（sample_rows 里存的是交易日位置）
    if mask is None:
        mask = bundle.labels.mask[t]
    cols = np.flatnonzero(mask)
    Xd = np.asarray(bundle.X[si, cols, :], dtype=F32)
    meta = bundle.meta

    # --- GBDT α 层 ---
    raw: dict[str, np.ndarray] = {}
    for spec in STOCK_SPECS:
        booster = load_booster(fold_dir / "gbdt" / f"{spec.key}.txt")
        raw[spec.key] = booster.predict(Xd).astype(F32)
    q_g = np.stack([raw[f"ex_q{int(a * 100)}"] for a in QUANTILES], axis=1).astype(F32)
    q_g_cal = conf_g.apply(q_g)
    p_g_cal = iso_g.transform(raw["ex_cls"])

    # --- CHSNet ---
    nn_used = False
    q_nn_cal = p_nn_cal = None
    if w_n > 0 and (fold_dir / "nn" / "chsnet.pt").exists() and conf_nn is not None and iso_nn is not None:
        import torch
        pack = torch.load(fold_dir / "nn" / "chsnet.pt", map_location="cpu", weights_only=True)
        seq_path = paths.cache / "seq_channels.npy"
        if seq_path.exists():
            seq_chan = np.load(seq_path, mmap_mode="r")
            seq_chan = np.asarray(seq_chan)
            Xr = cs_rank_day(Xd)
            t_arr = np.full(len(cols), t, dtype=np.int64)
            q_nn, p_nn = predict_chsnet(pack["state_dict"], int(pack["n_static"]), Xr, t_arr, cols, seq_chan)
            q_nn = np.clip(q_nn, -0.6, 0.6)
            q_nn_cal = conf_nn.apply(q_nn)
            p_nn_cal = iso_nn.transform(p_nn)
            nn_used = True

    if nn_used:
        ens_pre = w_g * q_g_cal + w_n * q_nn_cal
        p_pre = w_g * p_g_cal + w_n * p_nn_cal
        score_raw = w_g * _rank_pct(q_g_cal[:, 2]) + w_n * _rank_pct(q_nn_cal[:, 2])
    else:
        ens_pre = q_g_cal
        p_pre = p_g_cal
        score_raw = _rank_pct(q_g_cal[:, 2])
    q_ex = conf_ens.apply(ens_pre)                  # (n, 5) 校准后的 10 日超额分位
    p_ex = iso_ens.transform(p_pre)

    # --- MDD 风险预算（正数=回撤幅度） ---
    mdd50 = np.clip(raw["mdd_q50"] + mdd_shift50, 0.0, 1.0)
    mdd90 = np.clip(raw["mdd_q90"] + mdd_shift90, mdd50, 1.0)

    # --- β 层市场 ---
    mkt = predict_market_at(bundle, fold_dir / "market", t)
    q_abs = combine(mkt["q"], q_ex)
    path_ex = np.stack([raw["path_h1"], raw["path_h3"], raw["path_h5"], q_ex[:, 2]], axis=1).astype(F32)
    path_abs = path_ex + mkt["path"][None, :].astype(F32)
    path_abs[:, 3] = q_abs["q50"]
    trend, tag = classify_shape(path_abs, q_abs["q10"], q_abs["q90"])

    # --- 可解释性：用 ex_reg（排序模型）的 TreeSHAP（排除全市场共用的市场环境特征） ---
    reg_booster = load_booster(fold_dir / "gbdt" / "ex_reg.txt")
    drivers = top_drivers(reg_booster, Xd, meta, k=3, exclude_groups={"市场环境"})
    driver_txt = [format_drivers(d) for d in drivers]

    # --- 技术面上下文（最新一日） ---
    idx_map = {m["name"]: j for j, m in enumerate(meta)}
    close_real = panel.real_close[t, cols]
    amt20 = np.exp(np.asarray(bundle.X[si, cols, idx_map["log_amt_20"]])) if "log_amt_20" in idx_map else np.full(len(cols), np.nan)

    df = pd.DataFrame({
        "code": panel.codes[cols], "name": panel.names[cols], "board": panel.boards[cols],
        "close": np.round(close_real, 2),
        "score": np.round(_rank_pct(score_raw), 1),
        "p_up": np.round(q_abs["p_up"] * 100, 1),
        "p_big_up": np.round(q_abs["p_big_up"] * 100, 1),
        "p_big_down": np.round(q_abs["p_big_down"] * 100, 1),
        "exp_ret_pct": np.round(q_abs["q50"] * 100, 2),
        "q10_pct": np.round(q_abs["q10"] * 100, 2),
        "q25_pct": np.round(q_abs["q25"] * 100, 2),
        "q50_pct": np.round(q_abs["q50"] * 100, 2),
        "q75_pct": np.round(q_abs["q75"] * 100, 2),
        "q90_pct": np.round(q_abs["q90"] * 100, 2),
        "p_ex_up": np.round(p_ex * 100, 1),
        "ex_q10_pct": np.round(q_ex[:, 0] * 100, 2),
        "ex_q25_pct": np.round(q_ex[:, 1] * 100, 2),
        "ex_q50_pct": np.round(q_ex[:, 2] * 100, 2),
        "ex_q75_pct": np.round(q_ex[:, 3] * 100, 2),
        "ex_q90_pct": np.round(q_ex[:, 4] * 100, 2),
        "mdd_q50_pct": np.round(mdd50 * 100, 2),
        "mdd_q90_pct": np.round(mdd90 * 100, 2),
        "run_h1_pct": np.round(path_abs[:, 0] * 100, 2),
        "run_h3_pct": np.round(path_abs[:, 1] * 100, 2),
        "run_h5_pct": np.round(path_abs[:, 2] * 100, 2),
        "run_h10_pct": np.round(path_abs[:, 3] * 100, 2),
        "trend": trend, "path_tag": tag,
        "width80_pct": np.round((q_abs["q90"] - q_abs["q10"]) * 100, 2),
        "drivers": driver_txt,
        "amt20_yi": np.round(amt20 / 1e8, 2),
    })
    df["shape"] = df["trend"] + "·" + df["path_tag"]
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))

    # --- 市场温度计 ---
    mkt_series = bundle.market
    idx_info = {}
    for code, tag_i in (("000300.SH", "沪深300"), ("000852.SH", "中证1000"), ("000001.SH", "上证指数")):
        if code in list(panel.index_codes):
            s = panel.index_series(code).astype(np.float64)
            idx_info[tag_i] = {
                "code": code, "close": round(float(s[t]), 2),
                "ret_1d": round(float(s[t] / s[t - 1] - 1) * 100, 2),
                "ret_5d": round(float(s[t] / s[t - 5] - 1) * 100, 2),
                "ret_20d": round(float(s[t] / s[t - 20] - 1) * 100, 2),
            }
    mq = mkt["q"].astype(float) * 100
    p_mkt_cls = float(mkt["p_up"])                                 # 分类器 + Isotonic 校准
    p_mkt_quant = float((q_to_grid(mkt["q"]) > 0).mean())          # 分位分布隐含的 P(>0)
    p_mkt = 0.5 * (p_mkt_cls + p_mkt_quant)                        # 两个独立信号取平均
    if p_mkt >= 0.55:
        regime = "进攻"
    elif p_mkt <= 0.45:
        regime = "防守"
    else:
        regime = "中性"
    market_info = {
        "date": str(panel.dates[t]), "regime": regime,
        "p_up_10d": round(p_mkt * 100, 1),
        "p_up_quant": round(p_mkt_quant * 100, 1),
        "p_up_cls": round(p_mkt_cls * 100, 1),
        "q10_pct": round(mq[0], 2), "q25_pct": round(mq[1], 2), "q50_pct": round(mq[2], 2),
        "q75_pct": round(mq[3], 2), "q90_pct": round(mq[4], 2),
        "path_pct": [round(float(x) * 100, 2) for x in mkt["path"]],
        "breadth_ma20": round(float(mkt_series["breadth_ma20"][t]) * 100, 1),
        "breadth_ret5": round(float(mkt_series["breadth_ret5"][t]) * 100, 1),
        "mkt_vol_20": round(float(mkt_series["mkt_vol_20"][t]) * 100, 1),
        "disp_ret5": round(float(mkt_series["disp_ret5"][t]) * 100, 2),
        "limit_up_ratio": round(float(mkt_series["limit_up_ratio"][t]) * 100, 2),
        "limit_down_ratio": round(float(mkt_series["limit_down_ratio"][t]) * 100, 2),
        "mkt_amt_ratio": round(float(mkt_series["mkt_amt_ratio"][t]), 3),
        "indices": idx_info,
    }

    # --- 扇形图数据（Top 12） ---
    fan = {}
    hist_len = 30
    for _, r in df.head(12).iterrows():
        j = int(np.flatnonzero(panel.codes == r["code"])[0])
        hist = panel.real_close[max(0, t - hist_len + 1): t + 1, j].astype(np.float64)
        row_idx = int(np.flatnonzero(cols == j)[0])
        anchors = path_abs[row_idx:row_idx + 1]
        med = _interp_path(anchors, 10)[0]
        qs = {"q10": q_abs["q10"][row_idx], "q25": q_abs["q25"][row_idx],
              "q75": q_abs["q75"][row_idx], "q90": q_abs["q90"][row_idx], "q50": q_abs["q50"][row_idx]}
        scale = np.sqrt(np.arange(0, 11) / 10.0)
        band = {k: med + (qs[k] - qs["q50"]) * scale for k in ("q10", "q25", "q75", "q90")}
        fan[r["code"]] = {
            "hist": [round(float(x), 3) for x in hist],
            "med": [round(float(x), 4) for x in med],
            **{k: [round(float(x), 4) for x in v] for k, v in band.items()},
        }

    # --- 保存 ---
    date_tag = str(panel.dates[t]).replace("-", "")
    out_csv = paths.outputs / f"predictions_{date_tag}.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    df.head(30).to_csv(paths.outputs / f"top30_{date_tag}.csv", index=False, encoding="utf-8-sig")
    summary = {
        "date": str(panel.dates[t]), "generated_fold": fold_dir.name,
        "n_universe": int(len(df)), "weights": {"gbdt": w_g, "chsnet": w_n, "nn_used": nn_used},
        "market": market_info,
        "calibration": {"ex_shift50": conf_ens.shift_50, "ex_shift80": conf_ens.shift_80,
                        "mdd_shift50": mdd_shift50, "mdd_shift90": mdd_shift90},
        "top20": df.head(20)[["rank", "code", "name", "close", "score", "p_up", "exp_ret_pct",
                              "q10_pct", "q90_pct", "shape", "drivers"]].to_dict(orient="records"),
    }
    (paths.outputs / f"forecast_{date_tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    from .explain import group_gain_share
    try:
        q50_booster = load_booster(fold_dir / "gbdt" / "ex_q50.txt")
        imp = global_importance(q50_booster, meta, top=20, exclude_groups={"市场环境"})
        mkt_share = float(group_gain_share(q50_booster, meta).get("市场环境", 0.0))
    except Exception:
        imp, mkt_share = [], 0.0
    log(f"[forecast] {summary['date']} 可交易池 {len(df)} 只 | 市场: {regime} P(涨)={market_info['p_up_10d']}% "
        f"中位 {market_info['q50_pct']:+.2f}% | 权重 GBDT/CHSNet={w_g:.2f}/{w_n:.2f} nn_used={nn_used}")
    return {"date": summary["date"], "date_tag": date_tag, "df": df, "top": df.head(30).copy(),
            "market": market_info, "fan": fan, "summary": summary, "importance": imp,
            "mkt_gain_share": mkt_share, "calib": calib, "out_csv": str(out_csv)}
