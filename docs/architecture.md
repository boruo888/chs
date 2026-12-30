# CHS 架构说明

## 1. 目录结构

```
CHS系统/
├── chs/                        # 核心包（pip install -e . 后可 import chs）
│   ├── config.py               # 路径 / 股票池规则 / 滚动折切分（唯一配置入口）
│   ├── cli.py                  # python -m chs <import|build|train|predict|report|info>
│   ├── data/
│   │   ├── importer.py         # 通用日线导入（自备 CSV/Parquet，逐只或长表）→ data/raw
│   │   └── panel.py            # 对齐 (T×N) 矩阵 → data/cache/panel.npz；股票池掩码 universe_mask
│   ├── features/
│   │   ├── ops.py              # (T,N) 时间轴算子：shift/roll_mean/std/max/min/ema/corr…
│   │   └── engine.py           # 67 个特征 + 市场时间序列；build_and_cache
│   ├── labels.py               # 10 日（及 1/3/5 日）收益、超额、最大上攻/回撤标签
│   ├── dataset.py              # 取样行选择、gather_frame（X+多目标）、predict_rows
│   ├── models/
│   │   ├── gbdt.py             # 12 个 α 层任务定义与 LightGBM 训练/存取
│   │   ├── seqnet.py           # CHSNet（GRU+截面分位）、6 通道序列缓存、横截面 rank
│   │   ├── market_model.py     # β 层市场模型（10 个任务 + 校准）
│   │   ├── calibrate.py        # CQR 共形校准 / Isotonic / 可靠性表 / pinball
│   │   └── dist.py             # 分位网格 + β⊕α 独立和合成
│   ├── eval/
│   │   ├── metrics.py          # RankIC/ICIR/AUC/方向准确率/分位覆盖/多空分位
│   │   └── backtest.py         # 10 日调仓 A 股 T+1 回测（涨停/跌停/成本）
│   ├── pipeline.py             # run_fold：训练→校准→集成→市场层→合成→评估→落盘
│   ├── forecast.py             # 最新交易日预测：走势卡字段、扇形图数据、CSV/JSON
│   ├── explain.py              # TreeSHAP 驱动因子、全局增益重要性
│   ├── report.py               # 单文件 HTML 日报（内联 CSS + 手写 SVG）
│   └── __main__.py             # python -m chs
├── tests/                      # 22 个 unittest（导入/算子/标签/校准/合成/回测/形态）
├── docs/                       # 方法论、架构、本文件
├── scripts/                    # 示例脚本（每日流程等）
├── .github/                    # CI + Issue 模板
├── pyproject.toml / requirements.txt
└── data/ models/ outputs/ reports/ logs/   # 运行产物（.gitignore）
```

## 2. 数据流

```
使用者自备日线（CSV/Parquet：逐只文件目录，或含 code 列的单一长表）
   │ chs/data/importer.py  (列名规整 / 代码标准化 / 板块推断 / 写 universe.json)
   ▼
data/raw/daily/*.parquet (沪深A股 + 可选指数日线；可附 real_close.json 真实价映射)
   │ chs/data/panel.py  (对齐到交易日历, 缺失 NaN)
   ▼
data/cache/panel.npz  (T×N：6 fields + valid + real_factor + 指数收盘)
   │ chs/features/engine.py (矩阵化算子, 全市场约 100s)
   ▼
data/cache/features.npy (S×N×67 特征网格)
data/cache/market.npz   (T×19 市场状态序列)
data/cache/seq_channels.npy (6×T×N, CHSNet 序列通道)
   │ chs/labels.py (10日/1/3/5日收益、超额、runup、mdd)
   ▼
chs/pipeline.py  run_fold × {2024H2, 2025H2, 2026H2, live}
   ├── models/{fold}/gbdt/*.txt      12 个 α 任务
   ├── models/{fold}/nn/chsnet.pt    CHSNet
   ├── models/{fold}/market/*.txt    β 层 10 任务 + mkt_calib.json/mkt_iso.pkl
   ├── models/{fold}/calib.json      共形/回撤平移/集成权重
   ├── models/{fold}/test_preds.npz  测试段逐样本预测（报告复用）
   └── models/{fold}/summary.json    该折指标 + 回测曲线
   │ chs/forecast.py（live 折 + 最新特征行）
   ▼
outputs/predictions_YYYYMMDD.csv / top30_YYYYMMDD.csv / forecast_YYYYMMDD.json
reports/CHS_日报_YYYYMMDD.html
```

## 3. 关键约定

### 3.1 面板与缓存
- 面板数组全部 `float32`，形状 `(T, N)`；`valid[t,i]` 表示当日有行情；`codes` 形如 `000001.SZ`；
- 价格为使用者导入的价格序列（建议复权序列）；真实价 = `close * real_factor[i]`（单只股票常数；`real_factor` 来自可选的 `real_close.json`，未提供时恒为 1）；
- 特征网格只在 **1035 个取样日** 保存：2018-01 起每 5 个交易日的周频取样 + 2023-12 起全部交易日（验证/校准/测试/预测需要每日）；这样内存/磁盘从 4GB 降到 1.4GB。

### 3.2 滚动折（`chs/config.py::Settings.folds`）

| 折 | 训练 | 验证（早停/校准） | 测试（样本外） |
| --- | --- | --- | --- |
| 2024H2 | 2018-01-01 ~ 2023-12-31 | 2024-01-01 ~ 2024-06-30 | 2024-07-01 ~ 2024-12-31 |
| 2025H2 | 2018-01-01 ~ 2024-12-31 | 2025-01-01 ~ 2025-06-30 | 2025-07-01 ~ 2025-12-31 |
| 2026H2 | 2018-01-01 ~ 2025-12-31 | 2026-01-01 ~ 2026-06-30 | 2026-07-01 ~ 2026-12-31 |
| live | 2018-01-01 ~ 2026-06-30 | 2026-07-01 ~ 2026-12-31 | —（用于最新预测） |

### 3.3 模型文件与加载
- LightGBM 以文本保存（`model_to_string()`），`chas.models.gbdt.load_booster` 用 `model_str` 读取——规避 Windows 非 ASCII 路径下 C++ 文件接口失败；
- 校准器：`calib.json`（数值参数）+ `iso_*.pkl`（sklearn Isotonic）；
- CHSNet：`nn/chsnet.pt`（`{"state_dict": ..., "n_static": 67}`）。

### 3.4 CLI

```bash
python -m chs import --src <数据目录或长表文件> [--real-close rc.json --meta universe.json --limit N]
python -m chs build            # panel + features + seq channels
python -m chs train [--folds 2024H2,2025H2,2026H2,live --no-nn --epochs 5 --steps 110]
python -m chs predict          # 用 models/live 预测最新交易日
python -m chs report           # 生成 reports/CHS_日报_YYYYMMDD.html
python -m chs info
```

## 4. 性能参考（GTX 1080 Ti + Xeon E5-2698B v3，Windows 11）

| 步骤 | 耗时（本机参考：约 5,200 只 × 2,400 根日线） |
| --- | --- |
| import（取决于文件数量与格式） | 逐只 parquet：数秒到 1 分钟 |
| build（面板对齐 20s + 特征 105s + 序列通道 25s） | ~2.5 分钟 |
| 单个 fold（12 GBDT + CHSNet 5×110 步 + 市场层 + 评估） | ~3 分钟 |
| predict + report | < 20 秒 |

无 GPU 时 CHSNet 用 CPU 会慢约 10–20 倍，可加 `--no-nn` 只跑 GBDT 分支（此时权重 w_g=1）。
