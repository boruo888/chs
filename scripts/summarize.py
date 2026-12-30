# -*- coding: utf-8 -*-
"""打印滚动各折样本外指标汇总（Markdown 表），并列出最新 Top N 预测。

用法: python scripts/summarize.py [--top 15]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from chs.config import SETTINGS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    root = SETTINGS.paths.root
    rows = []
    for fold in SETTINGS.folds:
        p = root / "models" / fold["name"] / "summary.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8")))
    if rows:
        print("| 折 | 交易日 | RankIC | ICIR | IC胜率 | AUC_超额 | 绝对方向准确率 | 超额80%覆盖(前→后) | 绝对80%覆盖 | Brier | Top30年化 | 等权年化 | 超额年化 | 最大回撤 |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for s in rows:
            a, ab, bt = s["alpha"], s["abs"], s["backtest30"]
            print(f"| {s['name']} | {a['ic']['n_days']} | {a['ic']['rank_ic']:.4f} | {a['ic']['icir']:.2f} | "
                  f"{a['ic']['ic_pos_ratio']*100:.0f}% | {a['auc']:.3f} | {ab['dir_acc']*100:.1f}% | "
                  f"{a['band_raw']['cov_80']*100:.1f}%→{a['band_cal']['cov_80']*100:.1f}% | "
                  f"{ab['band']['cov_80']*100:.1f}% | {ab['brier']:.3f} | {bt.get('annual_return',0)*100:.1f}% | "
                  f"{bt.get('bench_ew_annual',0)*100:.1f}% | {bt.get('excess_annual',0)*100:.1f}% | "
                  f"{bt.get('max_drawdown',0)*100:.1f}% |")
    outs = sorted((root / "outputs").glob("top30_*.csv"))
    if outs:
        import pandas as pd
        df = pd.read_csv(outs[-1])
        print(f"\n最新预测 {outs[-1].name} Top{args.top}:")
        cols = ["rank", "code", "name", "close", "score", "p_up", "exp_ret_pct", "q10_pct", "q90_pct", "shape"]
        print(df[cols].head(args.top).to_string(index=False))


if __name__ == "__main__":
    main()
