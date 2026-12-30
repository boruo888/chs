# -*- coding: utf-8 -*-
"""市场 β 层：预测等权全市场未来 10 日收益分布（及 1/3/5 日中位路径）。

输入是 19 个市场级状态变量（指数动量/波动、宽度、离散度、涨跌停占比、成交额比等），
样本是「时间序列」而不是截面（每周 1 个点，2018 年起约 430 个训练样本），
所以用很小的树（num_leaves=7, max_depth=3）+ 早停，避免过拟合。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..features.engine import MARKET_FEATURES
from .calibrate import ConformalCalibrator, IsotonicProb
from .gbdt import MARKET_SPECS, QUANTILES, fit_booster_to_file, load_booster

F32 = np.float32

MKT_CLIP = {"mkt10": (-0.25, 0.25), "mkt5": (-0.20, 0.20), "mkt3": (-0.15, 0.15), "mkt1": (-0.10, 0.10)}


def market_design(bundle):
    """返回 Xm (T, Fm) 与目标字典 y（长度 T 的 1D 数组）。"""
    M = np.stack([bundle.market[k] for k in MARKET_FEATURES], axis=1).astype(F32)
    lab = bundle.labels
    y = {
        "mkt10": lab.mkt_fwd[10].astype(F32),
        "mkt5": lab.mkt_fwd[5].astype(F32),
        "mkt3": lab.mkt_fwd[3].astype(F32),
        "mkt1": lab.mkt_fwd[1].astype(F32),
    }
    y["mkt_dir"] = (y["mkt10"] > 0).astype(F32)
    return M, y


def _fit_rows(rows: np.ndarray, y: np.ndarray) -> np.ndarray:
    return rows[np.isfinite(y[rows])]


def fit_market_fold(bundle, train_rows: np.ndarray, es_rows: np.ndarray,
                    valid_rows: np.ndarray | None, test_rows: np.ndarray | None,
                    out_dir: Path, seed: int = 42, log=print) -> dict:
    """训练市场层全部任务，保存模型与校准器，返回验证/测试段预测。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    M, y = market_design(bundle)

    preds_valid: dict[str, np.ndarray] = {}
    preds_test: dict[str, np.ndarray] = {}
    infos = {}
    for spec in MARKET_SPECS:
        tgt = spec.target
        yv = y[tgt]
        tr = _fit_rows(train_rows, yv)
        es = _fit_rows(es_rows, yv)
        if len(tr) < 60:
            raise RuntimeError(f"市场模型训练样本不足: {len(tr)}")
        ytr = yv[tr].astype(F32)
        if tgt in MKT_CLIP:
            lo, hi = MKT_CLIP[tgt]
            ytr = np.clip(ytr, lo, hi)
        yev = yv[es].astype(F32)
        if tgt in MKT_CLIP:
            lo, hi = MKT_CLIP[tgt]
            yev = np.clip(yev, lo, hi)
        info = fit_booster_to_file(spec, M[tr], ytr, M[es], yev,
                                   out_dir / f"mkt_{spec.key}.txt", seed=seed, small=True,
                                   early_stopping=30)
        infos[spec.key] = info
        booster = load_booster(out_dir / f"mkt_{spec.key}.txt")
        if valid_rows is not None and len(valid_rows):
            preds_valid[spec.key] = booster.predict(M[valid_rows]).astype(F32)
        if test_rows is not None and len(test_rows):
            preds_test[spec.key] = booster.predict(M[test_rows]).astype(F32)

    calib: dict = {}
    if valid_rows is not None and len(valid_rows) > 30:
        yv = y["mkt10"][valid_rows]
        ok = np.isfinite(yv)
        conf = ConformalCalibrator()
        if ok.sum() > 30:
            conf.calibrate(yv[ok], preds_valid["mkt_q10"][ok], preds_valid["mkt_q25"][ok],
                           preds_valid["mkt_q75"][ok], preds_valid["mkt_q90"][ok])
        iso = IsotonicProb().fit(preds_valid["mkt_cls"][ok], y["mkt_dir"][valid_rows][ok])
        calib = {"conformal": conf.to_dict(), "n_valid": int(ok.sum())}
        (out_dir / "mkt_calib.json").write_text(json.dumps(calib, ensure_ascii=False, indent=1), encoding="utf-8")
        import pickle
        with open(out_dir / "mkt_iso.pkl", "wb") as f:
            pickle.dump(iso, f)

    return {"infos": infos, "preds_valid": preds_valid, "preds_test": preds_test,
            "valid_rows": valid_rows, "test_rows": test_rows}


def load_market_calibrators(out_dir: Path):
    import pickle
    out_dir = Path(out_dir)
    calib = json.loads((out_dir / "mkt_calib.json").read_text(encoding="utf-8"))
    conf = ConformalCalibrator.from_dict(calib["conformal"])
    with open(out_dir / "mkt_iso.pkl", "rb") as f:
        iso = pickle.load(f)
    return conf, iso


def predict_market_at(bundle, out_dir: Path, t_pos: int) -> dict:
    """对单个交易日 t 输出市场层分布（原始+校准后）。"""
    out_dir = Path(out_dir)
    M, _ = market_design(bundle)
    x = M[t_pos:t_pos + 1]
    raw = {}
    for spec in MARKET_SPECS:
        booster = load_booster(out_dir / f"mkt_{spec.key}.txt")
        raw[spec.key] = float(booster.predict(x)[0])
    conf, iso = load_market_calibrators(out_dir)
    q = np.array([[raw[f"mkt_q{int(a * 100)}"] for a in QUANTILES]], dtype=F32)
    q_cal = conf.apply(q)[0]
    p_up = float(iso.transform(np.array([raw["mkt_cls"]]))[0])
    return {
        "raw": raw,
        "q": q_cal.astype(F32),              # (5,) [0.1,0.25,0.5,0.75,0.9] 校准后
        "p_up": p_up,
        "path": np.array([raw["mkt_path_h1"], raw["mkt_path_h3"], raw["mkt_path_h5"], float(q_cal[2])], dtype=F32),
        "conf": conf,
    }
