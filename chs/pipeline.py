# -*- coding: utf-8 -*-
"""CHS 训练 / 评估流水线（滚动样本外）。

每个 fold：
  1. 装配训练表（周频）、验证表（每日，用于校准）、测试表（每日，完全样本外）
  2. 训练 α 层 12 个 LightGBM 任务 + 1 个 CHSNet（序列+截面双分支）
  3. 在验证段做 CQR 共形校准 + Isotonic 概率校准；按验证 RankIC 给 GBDT/CHSNet 定集成权重
  4. 训练 β 层市场模型（19 个市场状态 → 等权全市场 10 日分布）
  5. 合成绝对收益分布，计算 α/绝对/市场三层指标 + 10 日调仓回测
  6. 保存模型、校准器与测试段逐样本预测，供报告复用
"""
from __future__ import annotations

import json
import pickle
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from .config import SETTINGS, Settings
from .dataset import Bundle, gather_frame, load_bundle, select_rows
from .eval.backtest import run_topn_backtest
from .eval.metrics import (auc_overall, daily_rank_ic, decile_spread, direction_accuracy,
                           ic_summary, summarize_band)
from .models.calibrate import (ConformalCalibrator, IsotonicProb, brier, coverage,
                               pinball, reliability_table)
from .models.dist import combine
from .models.gbdt import QUANTILES, STOCK_SPECS, TARGET_CLIP, fit_booster_to_file, load_booster
from .models.market_model import fit_market_fold, load_market_calibrators
from .models.seqnet import (build_seq_channels_cache, cs_rank_by_date, fit_chsnet, predict_chsnet)

F32 = np.float32


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def frame_targets(bundle: Bundle) -> dict[str, np.ndarray]:
    lab = bundle.labels
    ex10 = lab.excess[10].astype(F32)
    return {
        "ex10": ex10,
        "ex5": lab.excess[5].astype(F32),
        "ex3": lab.excess[3].astype(F32),
        "ex1": lab.excess[1].astype(F32),
        "dir_ex": np.where(np.isfinite(ex10), (ex10 > 0).astype(F32), np.nan).astype(F32),
        "mdd": np.clip(-lab.mdd_10, 0.0, 0.6).astype(F32),
        "fwd10": lab.fwd[10].astype(F32),
    }


def zrank_by_date(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """每个交易日内把 v 转成 [-1,1] 分位（NaN→0）。"""
    import pandas as pd
    s = pd.Series(np.asarray(v, dtype=np.float64))
    pct = s.groupby(t).rank(pct=True).to_numpy()
    out = ((pct - 0.5) * 2.0).astype(F32)
    out[~np.isfinite(out)] = 0.0
    return out


def _stack_q(preds: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([preds[f"ex_q{int(a * 100)}"] for a in QUANTILES], axis=1).astype(F32)


def combine_frame(ex_q: np.ndarray, t_arr: np.ndarray, mkt_q_by_t: np.ndarray) -> dict[str, np.ndarray]:
    """对 frame 的每一行合成绝对收益分布（按交易日分组）。"""
    M = len(t_arr)
    out = {k: np.full(M, np.nan, dtype=F32) for k in ("q10", "q25", "q50", "q75", "q90", "p_up", "p_big_up", "p_big_down")}
    order = np.argsort(t_arr, kind="stable")
    ts = t_arr[order]
    uniq, starts = np.unique(ts, return_index=True)
    ends = np.r_[starts[1:], len(ts)]
    for a, b in zip(starts, ends):
        idx = order[a:b]
        mq = mkt_q_by_t[t_arr[idx[0]]]
        res = combine(mq, ex_q[idx])
        for k in out:
            out[k][idx] = res[k]
    return out


# ---------------------------------------------------------------------------
# 单折训练
# ---------------------------------------------------------------------------

def run_fold(bundle: Bundle, fold: dict, models_dir: Path, seed: int = 42,
             train_nn: bool = True, nn_epochs: int = 5, nn_steps: int = 110,
             nn_batch: int = 2048, log=print) -> dict:
    name = fold["name"]
    fold_dir = Path(models_dir) / name
    (fold_dir / "gbdt").mkdir(parents=True, exist_ok=True)
    (fold_dir / "market").mkdir(parents=True, exist_ok=True)
    (fold_dir / "nn").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"========== fold {name} ==========")

    targets = frame_targets(bundle)
    tr_rows = select_rows(bundle, *fold["train"], weekly=True)
    va_rows = select_rows(bundle, *fold["valid"], weekly=False)
    te_rows = select_rows(bundle, *fold["test"], weekly=False) if fold.get("test") else None

    tr = gather_frame(bundle, tr_rows, targets, None, tag=f"{name}/train")
    va = gather_frame(bundle, va_rows, targets, None, tag=f"{name}/valid")
    te = gather_frame(bundle, te_rows, targets, None, tag=f"{name}/test") if te_rows is not None else None

    cut = float(np.quantile(tr.t_pos, 0.90))
    fit_m = tr.t_pos < cut
    es_m = tr.t_pos >= cut
    log(f"[{name}] 早停切分: fit={int(fit_m.sum()):,} es={int(es_m.sum()):,} (cut t={cut:.0f})")

    # ---------------- 1) GBDT α 层 ----------------
    infos: dict = {}
    p_va: dict[str, np.ndarray] = {}
    p_te: dict[str, np.ndarray] = {}
    for k, spec in enumerate(STOCK_SPECS):
        ytr = tr.y[spec.target].copy()
        if spec.target in TARGET_CLIP:
            lo_c, hi_c = TARGET_CLIP[spec.target]
            ytr = np.clip(ytr, lo_c, hi_c)
        ts = time.time()
        info = fit_booster_to_file(
            spec, tr.X[fit_m], ytr[fit_m], tr.X[es_m], ytr[es_m],
            fold_dir / "gbdt" / f"{spec.key}.txt", seed=seed + k, early_stopping=40)
        infos[spec.key] = info
        booster = load_booster(fold_dir / "gbdt" / f"{spec.key}.txt")
        p_va[spec.key] = booster.predict(va.X).astype(F32)
        if te is not None:
            p_te[spec.key] = booster.predict(te.X).astype(F32)
        log(f"[{name}] gbdt {spec.key}: trees={info['n_trees']} best_it={info['best_iteration']} "
            f"({time.time() - ts:.0f}s)")

    # ---------------- 2) 校准（GBDT 单体） ----------------
    q_g_va = _stack_q(p_va)
    q_g_te = _stack_q(p_te) if te is not None else None
    conf_g = ConformalCalibrator().calibrate(va.y["ex10"], q_g_va[:, 0], q_g_va[:, 1], q_g_va[:, 3], q_g_va[:, 4])
    iso_g = IsotonicProb().fit(p_va["ex_cls"], va.y["dir_ex"])
    q_g_va_cal = conf_g.apply(q_g_va)
    q_g_te_cal = conf_g.apply(q_g_te) if q_g_te is not None else None
    p_g_va_cal = iso_g.transform(p_va["ex_cls"])
    p_g_te_cal = iso_g.transform(p_te["ex_cls"]) if te is not None else None

    # MDD 单侧共形
    mdd_shift50 = float(np.quantile(va.y["mdd"] - p_va["mdd_q50"], 0.50))
    mdd_shift90 = float(np.quantile(va.y["mdd"] - p_va["mdd_q90"], 0.90))

    # ---------------- 3) CHSNet ----------------
    nn_state = None
    nn_info = {}
    q_nn_va = p_nn_va = q_nn_te = p_nn_te = None
    conf_nn = None
    iso_nn = None
    w_g, w_n = 1.0, 0.0
    ic_g_va = ic_nn_va = float("nan")
    if train_nn:
        seq_path = bundle_paths_cache(bundle) / "seq_channels.npy"
        if seq_path.exists():
            seq_chan = np.load(seq_path)
        else:
            seq_chan = build_seq_channels_cache(bundle.panel, bundle_paths_cache(bundle))
        Xr_tr = cs_rank_by_date(tr.X, tr.t_pos)
        ts = time.time()
        nn_res = fit_chsnet(
            Xr_tr, tr.y["ex10"], tr.t_pos, tr.cols, seq_chan,
            es_idx=np.flatnonzero(es_m), fit_idx=np.flatnonzero(fit_m),
            epochs=nn_epochs, steps_per_epoch=nn_steps, batch=nn_batch, seed=seed, log=log)
        nn_state = nn_res["state_dict"]
        nn_info = {"best_epoch": nn_res["best_epoch"], "best_loss": nn_res["best_loss"],
                   "n_static": nn_res["n_static"], "epochs": nn_epochs, "sec": round(time.time() - ts, 1)}
        import torch
        torch.save({"state_dict": nn_state, "n_static": nn_res["n_static"]}, fold_dir / "nn" / "chsnet.pt")

        Xr_va = cs_rank_by_date(va.X, va.t_pos)
        q_nn_va, p_nn_va = predict_chsnet(nn_state, nn_res["n_static"], Xr_va, va.t_pos, va.cols, seq_chan)
        if te is not None:
            Xr_te = cs_rank_by_date(te.X, te.t_pos)
            q_nn_te, p_nn_te = predict_chsnet(nn_state, nn_res["n_static"], Xr_te, te.t_pos, te.cols, seq_chan)

        q_nn_va = np.clip(q_nn_va, -0.6, 0.6)
        q_nn_te = np.clip(q_nn_te, -0.6, 0.6) if q_nn_te is not None else None
        conf_nn = ConformalCalibrator().calibrate(va.y["ex10"], q_nn_va[:, 0], q_nn_va[:, 1],
                                                  q_nn_va[:, 3], q_nn_va[:, 4])
        iso_nn = IsotonicProb().fit(p_nn_va, va.y["dir_ex"])
        q_nn_va_cal = conf_nn.apply(q_nn_va)
        q_nn_te_cal = conf_nn.apply(q_nn_te) if te is not None else None
        p_nn_va_cal = iso_nn.transform(p_nn_va)
        p_nn_te_cal = iso_nn.transform(p_nn_te) if te is not None else None

        ic_g_va = float(np.mean(daily_rank_ic(q_g_va[:, 2], va.y["ex10"], va.t_pos)))
        ic_nn_va = float(np.mean(daily_rank_ic(q_nn_va[:, 2], va.y["ex10"], va.t_pos)))
        # 只有 NN 在验证段也有正 IC 才参与集成；否则权重全给 GBDT（不让坏模型污染分布）
        wg = max(ic_g_va, 0.0)
        wn = max(ic_nn_va, 0.0) if ic_nn_va > 0.015 else 0.0
        if wg + wn <= 0:
            wg, wn = 1.0, 0.0
        w_g, w_n = float(wg / (wg + wn)), float(wn / (wg + wn))
        log(f"[{name}] 验证 RankIC: GBDT={ic_g_va:.4f} CHSNet={ic_nn_va:.4f} → 权重 {w_g:.2f}/{w_n:.2f}")

    # ---------------- 4) 集成 + 二次共形 ----------------
    if train_nn and q_nn_va is not None:
        ens_pre_va = w_g * q_g_va_cal + w_n * q_nn_va_cal
        ens_pre_te = (w_g * q_g_te_cal + w_n * q_nn_te_cal) if te is not None else None
        p_pre_va = w_g * p_g_va_cal + w_n * p_nn_va_cal
        p_pre_te = (w_g * p_g_te_cal + w_n * p_nn_te_cal) if te is not None else None
    else:
        ens_pre_va = q_g_va_cal
        ens_pre_te = q_g_te_cal
        p_pre_va = p_g_va_cal
        p_pre_te = p_g_te_cal

    conf_ens = ConformalCalibrator().calibrate(va.y["ex10"], ens_pre_va[:, 0], ens_pre_va[:, 1],
                                               ens_pre_va[:, 3], ens_pre_va[:, 4])
    iso_ens = IsotonicProb().fit(p_pre_va, va.y["dir_ex"])
    q_ens_va = conf_ens.apply(ens_pre_va)
    q_ens_te = conf_ens.apply(ens_pre_te) if ens_pre_te is not None else None
    p_ens_va = iso_ens.transform(p_pre_va)
    p_ens_te = iso_ens.transform(p_pre_te) if te is not None else None

    # 综合得分：对（校准后的）中位数做日度分位排名后加权
    score_va = w_g * zrank_by_date(q_g_va_cal[:, 2], va.t_pos) + w_n * zrank_by_date(q_nn_va_cal[:, 2], va.t_pos) \
        if (train_nn and q_nn_va is not None) else zrank_by_date(q_g_va_cal[:, 2], va.t_pos)
    score_te = (w_g * zrank_by_date(q_g_te_cal[:, 2], te.t_pos) + w_n * zrank_by_date(q_nn_te_cal[:, 2], te.t_pos)
                if (te is not None and train_nn and q_nn_te is not None)
                else (zrank_by_date(q_g_te_cal[:, 2], te.t_pos) if te is not None else None))

    # ---------------- 5) 市场 β 层 ----------------
    va_dates = np.unique(va.t_pos)
    te_dates = np.unique(te.t_pos) if te is not None else None
    tr_dates = np.unique(bundle.sample_rows[tr_rows])  # 交易日位置
    cut_d = float(np.quantile(tr_dates, 0.90))
    mkt_res = fit_market_fold(
        bundle, tr_dates[tr_dates < cut_d], tr_dates[tr_dates >= cut_d],
        va_dates, te_dates, fold_dir / "market", seed=seed, log=log)
    mkt_conf, mkt_iso = load_market_calibrators(fold_dir / "market")

    def _mkt_arrays(res: dict, dates: np.ndarray):
        q_raw = np.stack([res[f"mkt_q{int(a * 100)}"] for a in QUANTILES], axis=1).astype(F32)
        q_cal = mkt_conf.apply(q_raw)
        p_cal = mkt_iso.transform(res["mkt_cls"])
        return q_cal, p_cal

    q_mkt_va, p_mkt_va = _mkt_arrays(mkt_res["preds_valid"], va_dates)
    T = bundle.panel.T
    mkt_q_by_t = np.full((T, 5), np.nan, dtype=F32)
    mkt_p_by_t = np.full(T, np.nan, dtype=F32)
    mkt_q_by_t[va_dates] = q_mkt_va
    mkt_p_by_t[va_dates] = p_mkt_va
    if te is not None:
        q_mkt_te, p_mkt_te = _mkt_arrays(mkt_res["preds_test"], te_dates)
        mkt_q_by_t[te_dates] = q_mkt_te
        mkt_p_by_t[te_dates] = p_mkt_te

    # 保存校准与元数据
    calib = {
        "conf_g": conf_g.to_dict(), "conf_nn": conf_nn.to_dict() if conf_nn else None,
        "conf_ens": conf_ens.to_dict(), "mdd_shift50": mdd_shift50, "mdd_shift90": mdd_shift90,
        "w_g": w_g, "w_n": w_n, "ic_g_va": ic_g_va, "ic_nn_va": ic_nn_va,
        "nn_info": nn_info, "gbdt_infos": infos,
        "mkt_conf": mkt_conf.to_dict(),
        "train_rows": len(tr), "valid_rows": len(va), "test_rows": len(te) if te is not None else 0,
        "cut_t": cut, "sec": round(time.time() - t0, 1),
    }
    (fold_dir / "calib.json").write_text(json.dumps(calib, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(fold_dir / "iso_g.pkl", "wb") as f:
        pickle.dump(iso_g, f)
    if iso_nn is not None:
        with open(fold_dir / "iso_nn.pkl", "wb") as f:
            pickle.dump(iso_nn, f)
    with open(fold_dir / "iso_ens.pkl", "wb") as f:
        pickle.dump(iso_ens, f)

    summary = {"name": name, "calib": calib, "sec": round(time.time() - t0, 1)}
    if te is None:
        log(f"[{name}] live 折训练完成（不评估），用时 {summary['sec']}s")
        return summary

    # ---------------- 6) 合成绝对分布 & 评估 ----------------
    abs_va = combine_frame(q_ens_va, va.t_pos, mkt_q_by_t)
    abs_te = combine_frame(q_ens_te, te.t_pos, mkt_q_by_t)
    q_mdd_va = np.stack([p_va["mdd_q50"] + mdd_shift50, p_va["mdd_q90"] + mdd_shift90], axis=1)
    q_mdd_te = np.stack([p_te["mdd_q50"] + mdd_shift50, p_te["mdd_q90"] + mdd_shift90], axis=1)
    path_te = np.stack([p_te["path_h1"], p_te["path_h3"], p_te["path_h5"], q_ens_te[:, 2]], axis=1)
    path_va = np.stack([p_va["path_h1"], p_va["path_h3"], p_va["path_h5"], q_ens_va[:, 2]], axis=1)

    # --- α 指标 ---
    ic = ic_summary(score_te, te.y["ex10"], te.t_pos)
    auc_ex = auc_overall(p_ens_te, te.y["dir_ex"])
    spread = decile_spread(score_te, te.y["ex10"], te.t_pos)
    band_ex_raw = summarize_band(te.y["ex10"], q_g_te[:, 0], q_g_te[:, 1], q_g_te[:, 2], q_g_te[:, 3], q_g_te[:, 4])
    band_ex_cal = summarize_band(te.y["ex10"], q_ens_te[:, 0], q_ens_te[:, 1], q_ens_te[:, 2], q_ens_te[:, 3], q_ens_te[:, 4])

    # --- 绝对指标 ---
    y_abs = te.y["fwd10"]
    dir_acc = direction_accuracy(abs_te["p_up"], y_abs)
    auc_abs = auc_overall(abs_te["p_up"], (y_abs > 0).astype(F32))
    brier_abs = brier(abs_te["p_up"], (y_abs > 0).astype(F32))
    rel_abs = reliability_table(abs_te["p_up"], (y_abs > 0).astype(F32), n_bins=10)
    band_abs = summarize_band(y_abs, abs_te["q10"], abs_te["q25"], abs_te["q50"], abs_te["q75"], abs_te["q90"])
    brier_ex = brier(p_ens_te, te.y["dir_ex"])
    rel_ex = reliability_table(p_ens_te, te.y["dir_ex"], n_bins=10)

    # --- 市场指标 ---
    mkt_y = bundle.labels.mkt_fwd[10][te_dates].astype(np.float64)
    mkt_ok = np.isfinite(mkt_y)
    mkt_metrics = {"n_days": int(mkt_ok.sum())}
    if mkt_ok.sum() > 5:
        mkt_p = p_mkt_te[mkt_ok]
        mkt_metrics.update({
            "dir_acc": float(((mkt_p > 0.5) == (mkt_y[mkt_ok] > 0)).mean()),
            "brier": brier(mkt_p, (mkt_y[mkt_ok] > 0).astype(F32)),
            "cov_80": coverage(mkt_y[mkt_ok], q_mkt_te[mkt_ok, 0], q_mkt_te[mkt_ok, 4]),
            "cov_50": coverage(mkt_y[mkt_ok], q_mkt_te[mkt_ok, 1], q_mkt_te[mkt_ok, 3]),
            "pinball_mean": float(np.mean([pinball(mkt_y[mkt_ok], q_mkt_te[mkt_ok, i], a)
                                           for i, a in enumerate(QUANTILES)])),
            "mae_median": float(np.mean(np.abs(q_mkt_te[mkt_ok, 2] - mkt_y[mkt_ok]))),
            "up_rate": float((mkt_y[mkt_ok] > 0).mean()),
        })

    # --- 回测 ---
    grid = np.full((bundle.panel.T, bundle.N), np.nan, dtype=F32)
    grid[te.t_pos, te.cols] = score_te
    bt30 = run_topn_backtest(bundle.panel, grid, bundle.labels.mask,
                             int(te_dates[0]), int(te_dates[-1]) + 1, top_n=30, hold=10, cost=0.003)
    bt50 = run_topn_backtest(bundle.panel, grid, bundle.labels.mask,
                             int(te_dates[0]), int(te_dates[-1]) + 1, top_n=50, hold=10, cost=0.003)

    # --- 保存 ---
    np.savez_compressed(
        fold_dir / "test_preds.npz",
        t_pos=te.t_pos, cols=te.cols, y_fwd10=te.y["fwd10"], y_ex10=te.y["ex10"], y_dir_ex=te.y["dir_ex"],
        score=score_te, p_ex_up=p_ens_te, ex_q=q_ens_te, ex_q_gbdt_raw=q_g_te, ex_q_gbdt=q_g_te_cal,
        q_abs=np.stack([abs_te["q10"], abs_te["q25"], abs_te["q50"], abs_te["q75"], abs_te["q90"]], axis=1),
        p_up_abs=abs_te["p_up"], p_big_up=abs_te["p_big_up"], p_big_down=abs_te["p_big_down"],
        q_mdd=q_mdd_te, path=path_te,
    )
    np.savez_compressed(
        fold_dir / "valid_preds.npz",
        t_pos=va.t_pos, cols=va.cols, y_fwd10=va.y["fwd10"], y_ex10=va.y["ex10"], y_dir_ex=va.y["dir_ex"],
        score=score_va, p_ex_up=p_ens_va, ex_q=q_ens_va, ex_q_gbdt=q_g_va_cal, p_up_abs=abs_va["p_up"],
    )

    summary.update({
        "alpha": {"ic": ic, "auc": auc_ex, "brier": brier_ex, "decile": spread,
                  "band_raw": band_ex_raw, "band_cal": band_ex_cal},
        "abs": {"dir_acc": dir_acc, "auc": auc_abs, "brier": brier_abs, "band": band_abs,
                "reliability": rel_abs},
        "alpha_reliability": rel_ex,
        "market": mkt_metrics,
        "backtest30": {**bt30.metrics, "dates": bt30.rebalance_dates,
                       "equity": bt30.equity.tolist(), "bench_ew": bt30.bench_ew.tolist(),
                       "bench_csi": bt30.bench_csi.tolist(), "period_ret": bt30.period_ret.tolist(),
                       "bench_ew_ret": bt30.bench_ew_ret.tolist(), "bench_csi_ret": bt30.bench_csi_ret.tolist()},
        "backtest50": {**bt50.metrics, "equity": bt50.equity.tolist()},
    })
    (fold_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[{name}] 完成: RankIC={ic['rank_ic']:.4f} ICIR={ic['icir']:.3f} AUC_ex={auc_ex:.3f} "
        f"绝对方向准确率={dir_acc:.3f} 80%覆盖={band_abs['cov_80']:.3f} "
        f"Top30年化={bt30.metrics.get('annual_return', float('nan')):.3f} 用时={summary['sec']}s")
    return summary


def bundle_paths_cache(bundle: Bundle) -> Path:
    return Path(SETTINGS.paths.cache)


def run_all_folds(bundle: Bundle, settings: Settings | None = None, folds: list[str] | None = None,
                  train_nn: bool = True, nn_epochs: int = 5, nn_steps: int = 110,
                  log=print) -> list[dict]:
    settings = settings or SETTINGS
    out = []
    for fold in settings.folds:
        if folds and fold["name"] not in folds:
            continue
        s = run_fold(bundle, fold, settings.paths.models, seed=settings.seed, train_nn=train_nn,
                     nn_epochs=nn_epochs, nn_steps=nn_steps, log=log)
        out.append(s)
    return out
