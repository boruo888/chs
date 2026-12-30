# -*- coding: utf-8 -*-
"""通用日线数据导入：把使用者自行准备的 CSV / Parquet 行情整理为 CHS 原始数据目录。

CHS 不内置任何行情下载器，也不分发任何数据；行情数据由使用者通过合规渠道自行准备。
本模块只做「格式规整 + 落盘」，支持两种输入布局：

1) 逐只文件目录：``<src>/000001.SZ.parquet``（或 ``.csv``）、``<src>/000300.SH.parquet`` …
   文件名（去扩展名）即证券代码；支持 ``sh600000`` / ``600000.SH`` / ``600000`` 等写法。

2) 单一长表文件：``<src>/daily.csv``（或 ``.parquet``），至少包含列：
   ``code, date, open, high, low, close, volume, amount``（可选 ``name``）。

每只证券的日线必需列：
   date                 YYYY-MM-DD（或可被 pandas 解析的日期）
   open/high/low/close  价格（建议使用「与真实价同口径的复权序列」，或直接使用真实价）
   volume               成交量（股）
   amount               成交额（元）
可选列：
   name                 证券简称（用于 ST/*ST/退 过滤与日报展示）

可选元数据：
   --meta <universe.json>        完整证券清单（结构与 data/README.md 一致）
                                 也可直接在 ``<src>/`` 下放 ``universe.json``；
                                 不提供时按代码前缀推断板块、简称用数据里的 name 或代码本身。
   --real-close <real_close.json> 各股票「最新真实（不复权）收盘价」映射 ``{code: price}``。
                                 你的价格若是后复权价，提供它可把展示价格折算回真实现价；
                                 若你的数据本身就是真实价（不复权/前复权），无需提供。
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

STD_COLS = ["open", "high", "low", "close", "volume", "amount"]

INDEX_FALLBACK_NAMES: dict[str, str] = {
    "000001.SH": "上证指数", "000300.SH": "沪深300", "000852.SH": "中证1000",
    "000905.SH": "中证500", "000016.SH": "上证50", "399001.SZ": "深证成指", "399006.SZ": "创业板指",
}
INDEX_CODES = set(INDEX_FALLBACK_NAMES.keys())


def normalize_code(raw: object) -> str:
    """把各种常见写法统一成 ``000001.SZ`` / ``600000.SH`` 形式。"""
    s = str(raw).strip().upper().replace("_", ".").replace(" ", "")
    for suf in (".XSHG", ".XSHE", ".SS"):
        if s.endswith(suf):
            s = s[: -len(suf)] + (".SH" if suf in (".XSHG", ".SS") else ".SZ")
    if s.endswith(".SHSE"):
        s = s[:-5] + ".SH"
    if "." in s:
        head, _, tail = s.partition(".")
        if tail in ("SH", "SZ", "BJ"):
            return f"{head.zfill(6)}.{tail}"
        # 未知后缀：按数字前缀重新推断
        s = head
    if s[:2] in ("SH", "SZ", "BJ") and len(s) == 8 and s[2:].isdigit():
        return f"{s[2:]}.{s[:2]}"
    if s[:1] in ("6", "9"):
        return f"{s.zfill(6)}.SH"
    if s[:1] in ("4", "8"):
        return f"{s.zfill(6)}.BJ"
    if s.isdigit():
        return f"{s.zfill(6)}.SZ"
    return str(raw).strip()


def infer_board(code: str) -> str:
    """按代码前缀推断板块（数据里没有板块字段时使用）。"""
    if code in INDEX_CODES:
        return "index"
    sym = code.split(".")[0]
    if code.endswith(".SH"):
        return "kcb" if sym.startswith("68") else "sh_main"
    if code.endswith(".SZ"):
        return "cyb" if sym.startswith("30") else "sz_main"
    return "bj"


def _read_csv(path: Path) -> pd.DataFrame:
    last: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:  # 常见于 Excel 导出的 GBK/ANSI CSV
            last = exc
    raise ValueError(f"无法识别 CSV 编码: {path}") from last


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix == ".csv":
        return _read_csv(path)
    raise ValueError(f"仅支持 .csv / .parquet 文件: {path}")


def _clean_day(df: pd.DataFrame, code: str) -> pd.DataFrame:
    """规整单只证券的日线：列名小写、日期解析、去重排序、剔除无效行。"""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in ["date", *STD_COLS] if c not in df.columns]
    if missing:
        raise ValueError(f"{code}: 缺少必需列 {missing}（需要 date/open/high/low/close/volume/amount）")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in STD_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date"])
    # 只保留正价格的有效交易日；成交量/成交额缺失时按 0 处理
    df = df[(df["close"] > 0) & (df["open"] > 0)]
    df["volume"] = df["volume"].fillna(0.0)
    df["amount"] = df["amount"].fillna(0.0)
    df = df.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)
    keep = ["date", *STD_COLS] + (["name"] if "name" in df.columns else [])
    return df[keep]


def _stock_record(code: str, name: str, board: str) -> dict:
    suffix = code.split(".")[-1]
    return {"code": code, "symbol": code.split(".")[0], "name": name,
            "market": 1 if suffix == "SH" else 0, "board": board}


def import_daily(src: Path | str, out_dir: Path | str, meta_path: Path | str, *,
                 real_close_json: Path | str | None = None, meta_json: Path | str | None = None,
                 limit: int | None = None, log=print) -> dict:
    """把使用者提供的行情导入 ``data/raw``。返回统计信息。

    参数
    ----
    src : 逐只文件目录，或单一长表 CSV/Parquet 文件
    out_dir : 输出目录（默认 ``data/raw/daily``）
    meta_path : 输出清单路径（默认 ``data/raw/universe.json``）
    real_close_json : 可选，最新真实收盘价映射；提供则写入 ``<out_dir>/../real_close.json``
    meta_json : 可选，已有证券清单（提供名称/板块）；若 ``<src>/universe.json`` 存在也会读取
    limit : 可选，只导入前 N 只（冒烟测试用）
    """
    src = Path(src)
    out_dir = Path(out_dir)
    meta_path = Path(meta_path)
    if not src.exists():
        raise FileNotFoundError(f"数据源不存在: {src}")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------- 1) 读取：逐只文件 或 单一长表 ----------
    frames: dict[str, pd.DataFrame] = {}
    names_from_data: dict[str, str] = {}
    if src.is_dir():
        files = sorted([p for p in src.iterdir() if p.suffix.lower() in (".parquet", ".pq", ".csv")])
        if not files:
            raise RuntimeError(f"{src} 下没有 .csv / .parquet 行情文件")
        for p in files:
            code = normalize_code(p.stem)
            try:
                df = _read_table(p)
                if "date" not in [str(c).strip().lower() for c in df.columns] and "code" in [str(c).strip().lower() for c in df.columns]:
                    raise ValueError("检测到长表文件，请把该文件单独作为 --src 传入")
                cleaned = _clean_day(df, code)
            except Exception as exc:  # noqa: BLE001
                log(f"[import][warn] 跳过 {p.name}: {exc}")
                continue
            if cleaned.empty:
                log(f"[import][warn] 跳过 {p.name}: 无有效行情行")
                continue
            frames[code] = cleaned
            if "name" in cleaned.columns and cleaned["name"].notna().any():
                names_from_data[code] = str(cleaned["name"].dropna().iloc[-1]).strip()
    else:
        raw = _read_table(src)
        raw.columns = [str(c).strip().lower() for c in raw.columns]
        if "code" not in raw.columns:
            raise ValueError("单一文件必须包含 code 列（长表格式：code,date,open,high,low,close,volume,amount）")
        raw["code"] = raw["code"].map(normalize_code)
        for code, g in raw.groupby("code", sort=True):
            try:
                cleaned = _clean_day(g, code)
            except Exception as exc:  # noqa: BLE001
                log(f"[import][warn] 跳过 {code}: {exc}")
                continue
            if cleaned.empty:
                continue
            frames[code] = cleaned
            if "name" in cleaned.columns and cleaned["name"].notna().any():
                names_from_data[code] = str(cleaned["name"].dropna().iloc[-1]).strip()

    if limit:
        codes = sorted(frames.keys())[:limit]
        frames = {c: frames[c] for c in codes}
        names_from_data = {c: names_from_data[c] for c in codes if c in names_from_data}
    if not frames:
        raise RuntimeError("没有可导入的有效行情（请检查文件格式与列名）")

    # 已有清单：--meta 参数 > (<src>/universe.json 若 src 为目录) > 输出目录现有 universe.json
    old_stocks: dict[str, dict] = {}
    for cand in (Path(meta_json) if meta_json else None,
                 (src / "universe.json") if src.is_dir() else None,
                 meta_path if meta_path.exists() else None):
        if cand and cand.exists():
            try:
                old = json.loads(cand.read_text(encoding="utf-8"))
                for s in old.get("stocks", []) + old.get("indices", []):
                    old_stocks[normalize_code(s["code"])] = s
            except Exception:  # noqa: BLE001
                pass

    # ---------- 2) 落盘逐只 parquet ----------
    rows_total = 0
    last_dates: list[str] = []
    for code in sorted(frames.keys()):
        df = frames[code].drop(columns=["name"], errors="ignore")
        df["date"] = pd.to_datetime(df["date"])
        df.to_parquet(out_dir / f"{code}.parquet", index=False)
        rows_total += len(df)
        last_dates.append(df["date"].iloc[-1].strftime("%Y-%m-%d"))

    # ---------- 3) 生成证券清单 ----------
    stocks, indices = [], []
    for code in sorted(frames.keys()):
        if code in INDEX_CODES:
            nm = old_stocks.get(code, {}).get("name") or names_from_data.get(code) or INDEX_FALLBACK_NAMES[code]
            indices.append(_stock_record(code, nm, "index"))
        else:
            nm = (old_stocks.get(code, {}).get("name") or names_from_data.get(code) or code)[:16]
            board = old_stocks.get(code, {}).get("board") or infer_board(code)
            stocks.append(_stock_record(code, nm, board))
    meta_path.write_text(json.dumps({
        "imported_at": datetime.now().isoformat(timespec="seconds"),
        "source": str(src),
        "stocks": stocks,
        "indices": indices,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- 4) 可选：真实收盘价映射 ----------
    real_path = out_dir.parent / "real_close.json"
    if real_close_json:
        rc = json.loads(Path(real_close_json).read_text(encoding="utf-8"))
        rc = {normalize_code(k): float(v) for k, v in rc.items() if v is not None and float(v) > 0}
        if real_path.exists():
            try:
                prev = json.loads(real_path.read_text(encoding="utf-8"))
                prev.update(rc)
                rc = prev
            except Exception:  # noqa: BLE001
                pass
        real_path.write_text(json.dumps(rc, ensure_ascii=False), encoding="utf-8")
    elif not real_path.exists():
        log("[import] 未提供 real_close.json：将把导入价格视为真实价格（real_factor = 1）")

    stats = {"stocks": len(stocks), "indices": len(indices), "rows": rows_total,
             "latest_date": max(last_dates) if last_dates else None,
             "out_dir": str(out_dir), "meta": str(meta_path)}
    log(f"[import] 完成：股票 {len(stocks)} 只，指数 {len(indices)} 只，共 {rows_total} 行，"
        f"最新交易日 {stats['latest_date']} → {out_dir}")
    return stats
