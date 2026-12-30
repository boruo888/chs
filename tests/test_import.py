# -*- coding: utf-8 -*-
"""通用行情导入器测试：逐只 CSV / 单一长表 Parquet → data/raw → 面板。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from chs.config import Paths
from chs.data.importer import import_daily, infer_board, normalize_code
from chs.data.panel import build_panel, load_panel


def _day_df(dates, base=10.0, name=None):
    n = len(dates)
    close = base * (1.0 + 0.01 * np.arange(n))
    df = pd.DataFrame({
        "date": pd.to_datetime(dates).strftime("%Y-%m-%d"),
        "open": close * 0.99, "high": close * 1.02, "low": close * 0.98, "close": close,
        "volume": 1e6, "amount": close * 1e6,
    })
    if name:
        df["name"] = name
    return df


class TestNormalize(unittest.TestCase):
    def test_codes(self):
        self.assertEqual(normalize_code("600000"), "600000.SH")
        self.assertEqual(normalize_code("sh600000"), "600000.SH")
        self.assertEqual(normalize_code("000001.sz"), "000001.SZ")
        self.assertEqual(normalize_code("SH600000"), "600000.SH")
        self.assertEqual(normalize_code("300750.XSHE"), "300750.SZ")
        self.assertEqual(normalize_code("830799"), "830799.BJ")

    def test_boards(self):
        self.assertEqual(infer_board("600000.SH"), "sh_main")
        self.assertEqual(infer_board("688001.SH"), "kcb")
        self.assertEqual(infer_board("000001.SZ"), "sz_main")
        self.assertEqual(infer_board("300001.SZ"), "cyb")
        self.assertEqual(infer_board("000300.SH"), "index")


class TestImportPerSymbol(unittest.TestCase):
    def test_csv_dir_import_and_panel(self):
        dates = pd.bdate_range("2025-01-02", periods=80)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "incoming"
            src.mkdir()
            _day_df(dates, 10.0, name="浦发银行").to_csv(src / "sh600000.csv", index=False)
            _day_df(dates, 5.0, name="平安银行").to_csv(src / "000001.csv", index=False)
            _day_df(dates, 3000.0, name="沪深300").to_csv(src / "000300.SH.csv", index=False)

            paths = Paths(root=Path(td))
            stats = import_daily(src, paths.raw_daily, paths.raw_meta, log=lambda *a: None)
            self.assertEqual(stats["stocks"], 2)
            self.assertEqual(stats["indices"], 1)
            self.assertTrue((paths.raw_daily / "600000.SH.parquet").exists())
            self.assertTrue((paths.raw_daily / "000001.SZ.parquet").exists())
            self.assertTrue((paths.raw_daily / "000300.SH.parquet").exists())

            meta = json.loads(paths.raw_meta.read_text(encoding="utf-8"))
            by_code = {s["code"]: s for s in meta["stocks"]}
            self.assertEqual(by_code["600000.SH"]["name"], "浦发银行")
            self.assertEqual(by_code["600000.SH"]["board"], "sh_main")
            self.assertEqual(by_code["000001.SZ"]["board"], "sz_main")

            build_panel(paths)
            panel = load_panel(paths=paths, mmap=False)
            self.assertEqual(panel.N, 2)
            self.assertEqual(panel.T, 80)
            self.assertEqual(list(panel.index_codes), ["000300.SH"])
            j = list(panel.codes).index("600000.SH")
            self.assertTrue(np.allclose(panel.close[:, j], 10.0 * (1 + 0.01 * np.arange(80)), rtol=1e-4))
            # 未提供 real_close.json → real_factor = 1
            self.assertTrue(np.allclose(panel.real_factor, 1.0))


class TestImportLongTable(unittest.TestCase):
    def test_long_parquet_and_real_close(self):
        dates = pd.bdate_range("2025-01-02", periods=60)
        a = _day_df(dates, 20.0)
        a["code"] = "000001.SZ"
        b = _day_df(dates, 30.0)
        b["code"] = "300001.SZ"
        b["name"] = "特锐德"
        long_df = pd.concat([a, b], ignore_index=True)
        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "daily.parquet"
            long_df.to_parquet(src_file, index=False)
            rc_file = Path(td) / "rc.json"
            rc_file.write_text(json.dumps({"000001.SZ": 40.0, "300001.SZ": 60.0}), encoding="utf-8")
            paths = Paths(root=Path(td))
            stats = import_daily(src_file, paths.raw_daily, paths.raw_meta,
                                 real_close_json=rc_file, log=lambda *a: None)
            self.assertEqual(stats["stocks"], 2)
            self.assertEqual(stats["indices"], 0)
            meta = json.loads(paths.raw_meta.read_text(encoding="utf-8"))
            boards = {s["code"]: s["board"] for s in meta["stocks"]}
            self.assertEqual(boards["300001.SZ"], "cyb")
            self.assertEqual(boards["000001.SZ"], "sz_main")
            build_panel(paths)
            panel = load_panel(paths=paths, mmap=False)
            # 000001.SZ 最后收盘 = 20*(1+0.01*59) = 31.8；真实价 40 → factor = 40/31.8
            self.assertAlmostEqual(float(panel.real_factor[list(panel.codes).index("000001.SZ")]),
                                   40.0 / 31.8, places=4)


if __name__ == "__main__":
    unittest.main()
