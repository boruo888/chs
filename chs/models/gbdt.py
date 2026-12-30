# -*- coding: utf-8 -*-
"""α 层（个股超额）与 β 层（市场）的 LightGBM 模型族。

每个「任务」只回答一个问题：
    reg       → 10 日超额收益的点预测（排序分）
    cls       → P(10 日超额 > 0)
    quantile  → 10 日超额收益的第 alpha 分位（q10/q25/q50/q75/q90）
    path      → 第 1/3/5 日超额中位数（拼出中位路径）
    mdd       → 未来 10 日最大回撤（损失，正数）的第 50/90 分位（风险预算）
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

F32 = np.float32

# 训练目标（Frame.y 的键）与裁剪范围
TARGET_CLIP = {
    "ex10": (-0.35, 0.35),
    "ex5": (-0.25, 0.25),
    "ex3": (-0.20, 0.20),
    "ex1": (-0.12, 0.12),
    "mdd": (0.0, 0.60),
    "dir_ex": (0.0, 1.0),
}
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    kind: str            # reg / cls / quantile
    target: str          # Frame.y 键
    alpha: float | None = None


# 个股 α 层任务清单（10 个模型）
STOCK_SPECS: list[ModelSpec] = [
    ModelSpec("ex_reg", "reg", "ex10"),
    ModelSpec("ex_cls", "cls", "dir_ex"),
    *(ModelSpec(f"ex_q{int(q * 100)}", "quantile", "ex10", q) for q in QUANTILES),
    *(ModelSpec(f"path_h{h}", "quantile", f"ex{h}", 0.5) for h in (1, 3, 5)),
    ModelSpec("mdd_q50", "quantile", "mdd", 0.50),
    ModelSpec("mdd_q90", "quantile", "mdd", 0.90),
]

# 市场 β 层任务清单（10 个模型，小模型、小样本）
MARKET_SPECS: list[ModelSpec] = [
    ModelSpec("mkt_reg", "reg", "mkt10"),
    ModelSpec("mkt_cls", "cls", "mkt_dir"),
    *(ModelSpec(f"mkt_q{int(q * 100)}", "quantile", "mkt10", q) for q in QUANTILES),
    *(ModelSpec(f"mkt_path_h{h}", "quantile", f"mkt{h}", 0.5) for h in (1, 3, 5)),
]


def _base_params(seed: int, small: bool = False) -> dict:
    if small:
        return dict(
            learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=40,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=3.0, n_estimators=400, random_state=seed,
            n_jobs=4, verbose=-1, importance_type="gain",
        )
    return dict(
        learning_rate=0.04, num_leaves=63, max_depth=-1, min_child_samples=2000,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_alpha=0.5, reg_lambda=5.0, n_estimators=600, random_state=seed,
        n_jobs=16, verbose=-1, importance_type="gain",
    )


def make_regressor(spec: ModelSpec, seed: int, small: bool = False):
    import lightgbm as lgb
    params = _base_params(seed, small)
    if spec.kind == "quantile":
        return lgb.LGBMRegressor(objective="quantile", alpha=float(spec.alpha), **params)
    if spec.kind == "reg":
        return lgb.LGBMRegressor(objective="regression", **params)
    if spec.kind == "cls":
        return lgb.LGBMClassifier(objective="binary", **params)
    raise ValueError(spec.kind)


def fit_model(spec: ModelSpec, X_tr: np.ndarray, y_tr: np.ndarray,
              X_es: np.ndarray | None = None, y_es: np.ndarray | None = None,
              seed: int = 42, small: bool = False, early_stopping: int = 40,
              min_trees: int | None = None):
    """训练单个任务；用时间上最后的 10% 做早停（而不是验证/校准段）。

    护栏：若早停给出的最优树数过少（< min_trees），改为在 fit+es 全量上用固定
    min_trees 棵树重训，避免「1 棵树」之类的退化模型（在制度切换期早停很常见）。
    """
    import lightgbm as lgb
    if min_trees is None:
        min_trees = 10 if small else 30
    model = make_regressor(spec, seed, small)
    y_tr = np.asarray(y_tr, dtype=F32)
    if spec.kind == "cls":
        y_tr = (y_tr > 0.5).astype(np.int32)
    callbacks = []
    eval_set = None
    if X_es is not None and len(X_es) > 0:
        y_es2 = np.asarray(y_es, dtype=F32)
        if spec.kind == "cls":
            y_es2 = (y_es2 > 0.5).astype(np.int32)
        eval_set = [(X_es, y_es2)]
        callbacks = [lgb.early_stopping(early_stopping, verbose=False)]
    model.fit(X_tr, y_tr, eval_set=eval_set, callbacks=callbacks)
    best_it = int(model.best_iteration_ or model.n_estimators or 0)
    if eval_set is not None and best_it < min_trees:
        X_all = np.concatenate([X_tr, X_es], axis=0)
        y_all = np.concatenate([y_tr, np.asarray(y_es, dtype=F32) if spec.kind != "cls"
                                else (np.asarray(y_es, dtype=F32) > 0.5).astype(np.int32)])
        if spec.kind == "cls":
            y_all = y_all.astype(np.int32)
        model2 = make_regressor(spec, seed, small)
        model2.set_params(n_estimators=min_trees)
        model2.fit(X_all, y_all)
        model2._chs_min_trees_refit = True  # type: ignore[attr-defined]
        return model2
    return model


def fit_booster_to_file(spec: ModelSpec, X_tr, y_tr, X_es, y_es, path, seed=42,
                        small=False, early_stopping=40, min_trees: int | None = None) -> dict:
    """训练并保存为 LightGBM 文本模型；返回元数据。"""
    model = fit_model(spec, X_tr, y_tr, X_es, y_es, seed=seed, small=small,
                      early_stopping=early_stopping, min_trees=min_trees)
    booster = model.booster_
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # 注意：LightGBM 的 C++ 文件接口在 Windows 非 ASCII 路径下会失败，
    # 统一走 Python 文本读写（model_to_string / model_str）。
    Path(path).write_text(booster.model_to_string(), encoding="utf-8")
    info = {"key": spec.key, "kind": spec.kind, "target": spec.target, "alpha": spec.alpha,
            "best_iteration": int(booster.best_iteration or booster.num_trees()),
            "n_trees": int(booster.num_trees()), "n_train": int(len(X_tr)),
            "min_trees_refit": bool(getattr(model, "_chs_min_trees_refit", False))}
    return info


def load_booster(path):
    import lightgbm as lgb
    from pathlib import Path
    return lgb.Booster(model_str=Path(path).read_text(encoding="utf-8"))
