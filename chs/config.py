# -*- coding: utf-8 -*-
"""全局配置：路径、股票池规则、训练/验证/测试切分、预测口径。

所有配置集中在 Python 数据类里（不引入 YAML 依赖），CLI 参数可以覆盖。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_root() -> Path:
    return Path(os.environ.get("CHS_ROOT", Path(__file__).resolve().parent.parent))


@dataclass
class Paths:
    root: Path = field(default_factory=_default_root)
    raw_daily: Path = field(init=False)
    raw_meta: Path = field(init=False)
    cache: Path = field(init=False)
    models: Path = field(init=False)
    outputs: Path = field(init=False)
    reports: Path = field(init=False)
    logs: Path = field(init=False)

    def __post_init__(self) -> None:
        self.raw_daily = self.root / "data" / "raw" / "daily"
        self.raw_meta = self.root / "data" / "raw" / "universe.json"
        self.cache = self.root / "data" / "cache"
        self.models = self.root / "models"
        self.outputs = self.root / "outputs"
        self.reports = self.root / "reports"
        self.logs = self.root / "logs"
        for p in (self.raw_daily, self.cache, self.models, self.outputs, self.reports, self.logs):
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class UniverseRules:
    """可交易股票池（每日截面）的过滤规则，全部只用当日及之前的信息。"""

    min_list_days: int = 120          # 上市（有数据）满 120 个交易日
    min_amount_20d: float = 3.0e7     # 过去 20 日成交额中位数 >= 3000 万元
    min_price: float = 1.5            # 收盘价不低于 1.5 元
    exclude_st: bool = True           # 名称含 ST / *ST / 退 的剔除（按最新名称，近似）
    exclude_bj: bool = True           # 北交所（30% 涨跌幅、流动性弱）默认不纳入主池
    min_hist_for_feature: int = 130   # 特征需要的最短历史


@dataclass
class Settings:
    horizon: int = 10                 # 预测期限：10 个交易日
    paths: Paths = field(default_factory=Paths)
    universe: UniverseRules = field(default_factory=UniverseRules)

    # --- 时间切分（滚动样本外评估）-----------------------------------------
    # 每年 7 月 1 日重训一次：用截至上年末的数据训练，上半年做早停/共形校准，
    # 下半年做完全样本外测试。三个测试段首尾相接（2024H2→2025H2→2026H2）。
    # 折与折之间天然有 6 个月 embargo，标签 10 日不会重叠泄漏。
    folds: list[dict] = field(default_factory=lambda: [
        {"name": "2024H2", "train": ("2018-01-01", "2023-12-31"),
         "valid": ("2024-01-01", "2024-06-30"), "test": ("2024-07-01", "2024-12-31")},
        {"name": "2025H2", "train": ("2018-01-01", "2024-12-31"),
         "valid": ("2025-01-01", "2025-06-30"), "test": ("2025-07-01", "2025-12-31")},
        {"name": "2026H2", "train": ("2018-01-01", "2025-12-31"),
         "valid": ("2026-01-01", "2026-06-30"), "test": ("2026-07-01", "2026-12-31")},
        {"name": "live", "train": ("2018-01-01", "2026-06-30"),
         "valid": ("2026-07-01", "2026-12-31"), "test": None},
    ])

    bench_code: str = "000300.SH"
    market_code: str = "000852.SH"    # 小盘风格参考指数（中证1000）
    embargo_days: int = 10
    seed: int = 20261230


SETTINGS = Settings()
