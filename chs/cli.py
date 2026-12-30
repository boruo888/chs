# -*- coding: utf-8 -*-
"""CHS 命令行入口：python -m chs <command> [options]。"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import __version__
from .config import SETTINGS


def cmd_import(args) -> None:
    from .data.importer import import_daily
    import_daily(args.src, SETTINGS.paths.raw_daily, SETTINGS.paths.raw_meta,
                 real_close_json=args.real_close or None, meta_json=args.meta or None,
                 limit=args.limit, log=print)


def cmd_build(args) -> None:
    import numpy as np
    from .data.panel import build_panel, load_panel
    from .features.engine import build_and_cache, select_sample_rows
    from .models.seqnet import build_seq_channels_cache

    t0 = time.time()
    print("[build] 1/3 对齐面板 …", flush=True)
    build_panel(SETTINGS.paths)
    panel = load_panel(paths=SETTINGS.paths, mmap=False)
    print(f"[build] 面板 T={panel.T} N={panel.N} 区间 {panel.dates[0]} ~ {panel.dates[-1]}", flush=True)
    print("[build] 2/3 计算特征 …", flush=True)
    rows = select_sample_rows(panel)
    res = build_and_cache(panel, SETTINGS.paths, rows, log=print)
    print(f"[build] 特征网格 {res}", flush=True)
    print("[build] 3/3 构建 CHSNet 序列通道 …", flush=True)
    ch = build_seq_channels_cache(panel, SETTINGS.paths)
    print(f"[build] 序列通道 {ch.shape}，总用时 {time.time() - t0:.0f}s", flush=True)


def cmd_train(args) -> None:
    from .dataset import load_bundle
    from .pipeline import run_all_folds
    from . import pipeline as pl

    folds = [f.strip() for f in args.folds.split(",") if f.strip()] if args.folds else None
    b = load_bundle(with_labels=True)
    print(f"[train] 样本网格 {b.S} 日 × {b.N} 股 × {b.F_dim} 特征", flush=True)
    res = []
    for fold in SETTINGS.folds:
        if folds and fold["name"] not in folds:
            continue
        folder = SETTINGS.paths.models / fold["name"]
        if args.skip_existing and (folder / "calib.json").exists():
            print(f"[train] 跳过已存在的 fold {fold['name']}", flush=True)
            continue
        s = pl.run_fold(b, fold, SETTINGS.paths.models, seed=SETTINGS.seed, train_nn=not args.no_nn,
                        nn_epochs=args.epochs, nn_steps=args.steps, nn_batch=args.batch, log=print)
        res.append({"name": s["name"], "sec": s.get("sec")})
    print("[train] 完成:", json.dumps(res, ensure_ascii=False), flush=True)


def cmd_predict(args) -> None:
    from .dataset import load_bundle
    from .forecast import build_forecast

    b = load_bundle(with_labels=True)
    fold_dir = SETTINGS.paths.models / (args.fold or "live")
    fc = build_forecast(b, fold_dir, SETTINGS, log=print)
    print(f"[predict] 已保存 {fc['out_csv']}", flush=True)
    print(fc["top"][["rank", "code", "name", "close", "score", "p_up", "exp_ret_pct", "q10_pct", "q90_pct", "shape"]]
          .head(15).to_string(index=False), flush=True)


def cmd_report(args) -> None:
    from .dataset import load_bundle
    from .forecast import build_forecast
    from .report import generate_report

    b = load_bundle(with_labels=True)
    fold_dir = SETTINGS.paths.models / (args.fold or "live")
    fc = build_forecast(b, fold_dir, SETTINGS, log=print)
    out = generate_report(fc, SETTINGS)
    print(f"[report] {out}", flush=True)


def cmd_info(args) -> None:
    from .data.panel import load_panel
    meta_path = SETTINGS.paths.cache / "panel_meta.json"
    print(f"CHS {__version__}  root={SETTINGS.paths.root}")
    if meta_path.exists():
        print("panel:", meta_path.read_text(encoding="utf-8"))
    else:
        print("尚未构建面板，请先运行 python -m chs build")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="chs", description="CHS — A股 10 日走势概率预测系统")
    ap.add_argument("--version", action="version", version=f"CHS {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("import", help="导入自备日线数据（CSV/Parquet，逐只文件或单一长表）")
    p.add_argument("--src", required=True, help="逐只文件目录，或单一长表 .csv/.parquet 文件")
    p.add_argument("--real-close", default="", help="可选：最新真实收盘价映射 JSON（价格若为复权序列时提供）")
    p.add_argument("--meta", default="", help="可选：证券清单 universe.json（提供简称/板块）")
    p.add_argument("--limit", type=int, default=None, help="只导入前 N 只（冒烟测试）")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("build", help="对齐面板 + 计算特征网格 + 序列通道")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("train", help="滚动训练 3 个评估折 + live 折")
    p.add_argument("--folds", default="", help="逗号分隔，如 2024H2,2025H2,2026H2,live")
    p.add_argument("--no-nn", action="store_true")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--steps", type=int, default=110)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--skip-existing", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="用 live 折模型预测最新交易日")
    p.add_argument("--fold", default="live")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("report", help="生成单文件 HTML 日报")
    p.add_argument("--fold", default="live")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("info", help="查看数据与缓存状态")
    p.set_defaults(func=cmd_info)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
