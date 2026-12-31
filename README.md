<div align="center">

# CHS · Cross-sectional Horizon System

**A 股「未来 10 个交易日走势」概率预测系统** · 数据 → 特征 → 模型 → 校准 → 评估 → 日报 全链路开源

<div align="center">
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a> <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python"></a> <a href="tests/"><img src="https://img.shields.io/badge/tests-22%20passed-brightgreen" alt="Tests"></a> <a href="https://www.chinahs.net"><img src="https://img.shields.io/badge/Live%20Demo-www.chinahs.net-2563EB" alt="Live Demo"></a> <a href="#-社区--加入微信群"><img src="https://img.shields.io/badge/WeChat-CHS%20%E4%BA%A4%E6%B5%81%E7%BE%A4-07C160?logo=wechat&logoColor=white" alt="WeChat"></a>
</div>

</div>

> 给定 t 日收盘，CHS 对每只可交易 A 股回答同一个问题：**未来 10 个交易日，它上涨的概率多大？大概在什么区间？走成什么形态？中途可能回撤多少？**
> 并且这些数字的**区间覆盖率、排序能力、方向准确率**都经过滚动样本外检验。

![CHS 系统架构](assets/architecture.png)

## 📰 News

- **[2026-12-31]** 文档改版：新增在线演示「CHS 仿真台」(www.chinahs.net) 图文展示与微信交流群入口。
- **[2026-12-31]** 开源仓库 `boruo888/chs` 公开（MIT 协议）：不含任何数据抓取/下载代码，行情数据完全由使用者自备。
- **[2026-12-30]** CHS v0.1.0 发布：β+α 两层十日前瞻、CQR 共形校准、走势形态语言、TreeSHAP 驱动因子、单文件 HTML 日报。
- **[2026-12-30]** 「CHS 仿真台」上线：[www.chinahs.net](https://www.chinahs.net)。

## 🌐 在线演示 · CHS 仿真台

👉 **[https://www.chinahs.net](https://www.chinahs.net)** — 无需安装，打开即看 CHS 对全市场 4,000+ 只 A 股的 10 日概率预测、市场温度计与样本外回放绩效。

![CHS 仿真台 · 总览](assets/site_home.png)

| 页面 | 地址 | 内容 |
| --- | --- | --- |
| 总览 | [/](https://www.chinahs.net/) | CHS Demo 模拟仿真账本：累计已实现、胜率、回撤、累计曲线、最近平仓 |
| 示例预测 | [/showcase](https://www.chinahs.net/showcase) | 当日 12 只样本的 10 日概率快照 + 校准后扇形图 |
| 分值 | [/picks](https://www.chinahs.net/picks) | 综合得分 Top 30：P(涨)、10 日预期、80% 区间、走势形态 |
| 信号 | [/signals](https://www.chinahs.net/signals) | 市场温度计：制度判定（进攻/中性/防守）、宽度、波动、涨跌停、10 日分布 |
| 个股 | [/stock](https://www.chinahs.net/stock) | 输入代码或名称，查看单股 10 日走势卡、扇形图与回撤预算 |
| 回放 / 绩效 | [/performance](https://www.chinahs.net/performance) | 滚动 3 折样本外成绩：RankIC、ICIR、覆盖率、Brier、Top30 回测 |
| 交易记录 | [/trades](https://www.chinahs.net/trades) | CHS Demo 模拟账本已平仓明细 |

<div align="center">
<img src="assets/site_showcase.png" width="49%">
<img src="assets/site_signals.png" width="49%">
<br>
<img src="assets/site_picks.png" width="49%">
<img src="assets/site_performance.png" width="49%">
<br>
<sub>示例预测 · 市场信号 · 分值 Top30 · 回放 / 绩效</sub>
</div>

> ⚠️ 仿真台仅展示 CHS 每日预测输出与「CHS Demo」模拟账本的公开只读视图，不连接任何券商或交易系统；所有内容仅供研究展示，不构成投资建议。

## 💡 为什么从零开发 CHS

CHS 诞生于我们对两个优秀开源项目 **开源的 Kronos**（金融 K 线基座模型）与 **微软 Qlib** 的长期学习与借鉴：两者各有非常值得学习的地方，但「修修补补」已无法解决结构性缺口，所以我们决定**参考它们的优点、重写一套自己的系统（代码完全自研、不照搬）**，只围绕一件事做到极致：**10 日走势的概率化预测**。

| 我们参考的优点 | 对应的不足 | CHS 的独有回答 |
| --- | --- | --- |
| **开源的 Kronos**：把 K 线 OHLCV 离散成层次化 token，用自回归 Transformer 在 45 个交易所、120+ 亿条 K 线上预训练，采样生成多条未来 K 线路径（mini 4.1M / small 24.7M / base 102.3M） | 基座参数量大、微调与采样推理吃 GPU（large 499M 未开源）；采样路径给扇形带但区间覆盖无有限样本保证；缺 A 股截面排序、T+1/涨跌停适配与可解释性 | **轻量 CHSNet**（GRU + 截面分位头，1080 Ti 单卡 2 分钟/折）+ **CQR 共形校准**（覆盖率可检验） |
| **Qlib**：端到端研究工作流、因子库、IC 评价、回测 | 只做 1 日截面排序（点预测）；股票池用全期成交额存在前视偏差；无不确定性、无形态、无解释 | **β+α 两层 10 日概率预测**：市场分布与个股超额分布分别建模、分别校准、独立和合成 |
| 两者共同的空白 | 都给不出「强势上行·单边」「震荡偏强·冲高回落」这样的走势语言；黑箱特征 | **走势形态语言**（趋势档 × 路径型）+ **逐股 TreeSHAP 驱动因子** + **回撤预算** |
| — | — | **市场温度计 + 制度判定**（宽度、波动、涨跌停比、流动性、市场 10 日分布） |
| — | 行情数据获取依赖特定数据源、不易替换 | **数据完全自备**：通用导入器（CSV/Parquet，逐只文件或单一长表，自动板块推断与日历对齐）+ 矩阵对齐缓存 + 一条命令跑全流程；本仓库不分发数据、不绑定数据源 |

## 📈 样本外成绩（滚动 3 折，2024H2 → 2025H2 → 2026H2，共 366 个交易日）

每一折：用截至上年末的数据训练 → 上半年做早停 / 共形校准 / 定集成权重 → 下半年**完全样本外**测试。

| 测试段 | 交易日 | RankIC | ICIR | IC胜率 | AUC(超额) | 绝对方向准确率 | 超额80%覆盖(校准前→后) | 绝对80%覆盖 | Brier | Top30年化 | 等权年化 | 超额年化 | 最大回撤 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2024H2 | 125 | **0.1262** | 0.70 | 76% | 0.548 | 55.5% | 79.4% → 83.2% | 80.6% | 0.244 | 35.6% | 58.9% | −23.3% | −7.1% |
| 2025H2 | 126 | **0.0778** | 0.56 | 71% | 0.505 | 48.8% | 80.4% → 83.3% | 83.3% | 0.254 | 5.6% | 38.9% | −33.3% | −4.7% |
| 2026H2 | 115 | **0.2181** | 1.26 | 90% | 0.565 | 52.8% | 74.9% → 81.1% | 74.0% | 0.247 | 15.8% | −30.7% | +46.6% | −20.1% |
| **汇总（样本外）** | **366** | **0.1384** | **0.79** | **79%** | **0.540** | **52.1%** | **78.3% → 82.6%** | **79.4%** | **0.249** | — | — | — | — |

- **十档多空差**：按综合得分分十档，最高档 − 最低档的 10 日超额 = **+2.62%/期**（未扣成本）；
- **Top30 组合**（扣双边 0.30% 成本、涨停买不进、跌停顺延）：样本外 35 个持仓期，总收益 **+26.5%**（年化 18.4%）vs 全市场等权 +24.2%（年化 16.9%）vs 沪深300 +9.1%（年化 6.5%）；最大回撤 −20.1% vs 等权 −22.9%。**相对等权的年化超额不大**，价值主要体现在 2026H2 防守段（等权 −30.7% 时仍 +15.8%）；
- **诚实面对弱点**：2025H2（普涨行情）IC 偏低（0.078）、绝对方向准确率 48.8%；2026H2 绝对 80% 区间实际覆盖 74.0%（低于名义 80%，制度切换时共形校准的可交换假设会失效）。详见 [docs/methodology.md §9 局限](docs/methodology.md)。

**最新一期（2026-12-30 收盘）**：市场温度计「防守」——等权全市场 10 日上涨概率 **42%**（分位分布隐含 53% · 分类器 31%）、中位 **+0.65%**、80% 区间 **−9.3% ~ +8.3%**；宽度 24%（站上 20 日线）。

<details>
<summary>展开：2026-12-30 Top 10（完整 4,285 只见 <a href="https://www.chinahs.net/picks">仿真台 /picks</a> 或 <code>outputs/predictions_20261230.csv</code>）</summary>

| # | 代码 | 名称 | 收盘 | 20日均额(亿) | 综合分 | P(涨) | 10日预期 | 80%区间 | 形态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 688246.SH | 嘉和美康 | 8.43 | 0.66 | 100 | 56.2% | +1.72% | −10.4% ~ +16.9% | 震荡偏强·区间震荡 |
| 2 | 688511.SH | 天微电子 | 8.58 | 0.40 | 100 | 56.5% | +1.83% | −10.4% ~ +16.8% | 震荡偏强·区间震荡 |
| 3 | 603255.SH | 鼎际得 | 18.34 | 0.52 | 100 | 54.8% | +1.39% | −10.9% ~ +15.5% | 震荡偏强·区间震荡 |
| 4 | 603151.SH | 邦基科技 | 13.88 | 1.20 | 99.9 | 53.7% | +0.93% | −11.1% ~ +14.6% | 震荡偏强·区间震荡 |
| 5 | 600212.SH | 绿能慧充 | 3.38 | 0.44 | 99.9 | 55.4% | +1.22% | −10.0% ~ +14.6% | 震荡偏强·区间震荡 |
| 6 | 301228.SZ | 实朴检测 | 25.97 | 0.69 | 99.9 | 54.6% | +1.17% | −10.6% ~ +15.1% | 震荡偏强·区间震荡 |
| 7 | 301557.SZ | 常友科技 | 53.86 | 1.20 | 99.9 | 53.2% | +0.86% | −11.1% ~ +14.0% | 震荡偏强·区间震荡 |
| 8 | 600671.SH | 天目药业 | 11.17 | 0.42 | 99.8 | 54.8% | +1.16% | −10.1% ~ +13.5% | 震荡偏强·区间震荡 |
| 9 | 603261.SH | 立航科技 | 41.84 | 1.03 | 99.8 | 51.8% | +0.55% | −12.0% ~ +15.1% | 震荡偏强·区间震荡 |
| 10 | 301259.SZ | 艾布鲁 | 7.02 | 1.36 | 99.8 | 54.3% | +1.16% | −11.1% ~ +16.5% | 震荡偏强·区间震荡 |

</details>

> 注：模型当前偏好高波动中小盘（基础可交易池内 20 日均额 0.4–1.4 亿），这是历史样本中量价因子更敏感的区域；**不是投资建议**，实盘需自行叠加流动性、ST/退市、行业分散等风控。

![单文件 HTML 日报预览](reports/preview.png)

## 🧠 每只股票的「10 日走势卡」字段

| 字段 | 含义 |
| --- | --- |
| `score` | 综合得分（0~100）：GBDT 与 CHSNet 校准后中位数的日度分位排名加权 |
| `p_up / p_big_up / p_big_down` | 未来 10 日：上涨概率 / 涨超 +5% 概率 / 跌超 −5% 概率（β+α 分布合成） |
| `exp_ret_pct`、`q10_pct…q90_pct` | 10 日预期（中位）与 80%/50% 区间（共形校准） |
| `p_ex_up`、`ex_q10…ex_q90_pct` | **相对全市场等权**的超额方向概率与超额分位（α 层） |
| `run_h1/h3/h5/h10_pct` | 中位路径的 1/3/5/10 日累计收益锚点（画扇形图用） |
| `trend / path_tag / shape` | 趋势档（强势上行…加速下跌）× 路径型（单边、冲高回落、探底回升…） |
| `mdd_q50_pct / mdd_q90_pct` | 回撤预算：未来 10 日内最大回撤（正数=损失幅度）的 50% / 90% 分位 |
| `drivers` | 精确 TreeSHAP 贡献最大的 3 个**个股特征**（中文名 + 贡献百分点） |
| `amt20_yi`、`close` | 20 日均成交额（亿）、真实收盘价 |

## 🚀 快速开始

```bash
git clone https://github.com/boruo888/chs.git
cd chs
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pip install torch --index-url https://download.pytorch.org/whl/cu118   # 可选：CHSNet 分支（无 GPU 可跳过）

# ① 准备你自己的日线数据（CSV/Parquet 逐只文件目录，或含 code 列的单一长表），放到任意目录如 my_data/
python -m chs import --src my_data/   # 也可以 --src my_data/daily.csv；格式见 data/README.md
python -m chs build                   # ② 对齐面板 + 67 特征 + CHSNet 序列通道（约 2.5 分钟）
python -m chs train                   # ③ 滚动 3 折 + live 折（每折约 3 分钟，GTX 1080 Ti）
python -m chs predict                 # ④ 最新交易日预测 → outputs/predictions_*.csv / top30_*.csv / forecast_*.json
python -m chs report                  # ⑤ 单文件 HTML 日报 → reports/CHS_日报_YYYYMMDD.html
```

- 只想用 GBDT 分支：`python -m chs train --no-nn`；只重训线上折：`python -m chs train --folds live`；
- 日常一键脚本：`scripts/run_daily.ps1`（Windows）/ `scripts/run_daily.sh`（Linux/macOS），默认从 `data/incoming/` 导入新数据；
- 单元测试：`python -m unittest discover -s tests`（22 个用例，约 2 秒）。

### 数据准备（完全自备）

**本仓库不包含、不分发任何行情数据，也不包含任何数据下载/抓取代码。** 每只证券的日线需包含 `date, open, high, low, close, volume, amount`（可选 `name`），推荐复权序列；支持逐只文件目录（`000001.SZ.parquet/.csv`）或单一长表（列 `code, date, ...`）。强烈建议同时提供 `000300.SH` 或 `000001.SH` 指数日线作为交易日历与市场环境特征来源。若用复权价并希望展示真实价格，可另附 `real_close.json`。完整说明见 **[data/README.md](data/README.md)**。

## 📁 系统结构

```
chs/                    核心包
├── data/               importer.py（通用 CSV/Parquet 导入）· panel.py（矩阵对齐）
├── features/           ops.py（矩阵算子）· engine.py（67 特征 + 市场温度计）
├── labels.py           10 日收益/超额/最大上攻/最大回撤标签
├── dataset.py          时间切分、取样、Frame 装配
├── models/             gbdt.py（12 任务）· seqnet.py（CHSNet）· market_model.py（β 层）
│                       calibrate.py（CQR + Isotonic）· dist.py（分布合成）
├── eval/               metrics.py（IC/覆盖/分位损失）· backtest.py（A 股 T+1 回测）
├── pipeline.py         run_fold：训练→校准→集成→合成→评估
├── forecast.py         最新交易日 10 日走势卡生成
├── explain.py          TreeSHAP 驱动因子 / 全局重要性
├── report.py           单文件 HTML 日报（内联 CSS + 手写 SVG）
└── cli.py              python -m chs
assets/                 README 用图（架构图、仿真台截图、微信群码）
tests/                  22 个单元测试
docs/                   methodology.md（方法论）· architecture.md（架构）
scripts/                run_daily.ps1 / run_daily.sh / summarize.py
.github/                CI（3 个 Python 版本跑单测）+ Issue/PR 模板
data/ models/ outputs/ reports/ logs/   运行产物（.gitignore）
```

更多细节：[docs/methodology.md](docs/methodology.md)（β+α 两层、共形校准公式、形态语言、评估协议、与开源 Kronos/Qlib 的差异、局限）· [docs/architecture.md](docs/architecture.md) · [ROADMAP.md](ROADMAP.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · English: [README.en.md](README.en.md)

## 🗺 路线图

- [x] 通用数据导入器（CSV/Parquet 逐只/长表，数据完全自备）
- [x] β+α 两层 10 日概率预测、CQR 共形校准、Isotonic 概率校准
- [x] 走势形态语言、TreeSHAP 驱动因子、回撤预算
- [x] 滚动 3 折样本外评估 + A 股 T+1 回测 + 单文件 HTML 日报
- [x] 在线展示「CHS 仿真台」[www.chinahs.net](https://www.chinahs.net)
- [ ] 分钟级 / 行业相对强度数据融合（盘中形态、板块轮动特征）
- [ ] 更严谨的 point-in-time 全历史股票池（含退市股，消除幸存者偏差）
- [ ] 条件共形（按制度/波动分层的 Mondrian conformal）与路径 80% 带
- [ ] 本地 Web 看板（FastAPI + 静态页）、Docker 镜像与在线 Demo
- [ ] 中英双语文档完善、论文级方法论白皮书与消融实验

完整方向见 [ROADMAP.md](ROADMAP.md)，欢迎开 Issue 认领。

## 💬 社区 · 加入微信群

欢迎加入 **CHS 微信交流群**，一起讨论 10 日走势预测、因子、校准方法与系统完善。扫码添加微信（请备注「CHS」），拉你进群：

<div align="center">
<img src="assets/wechat_group.png" width="220" alt="CHS 微信群">
<br>
<sub>添加微信 · 备注「CHS」拉群</sub>
</div>

- Bug / 功能建议：直接开 [Issue](../../issues) 或提 PR（见 [CONTRIBUTING.md](CONTRIBUTING.md)）；
- 参与贡献前请阅读 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。

## 🙏 致谢

- [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos)（开源的金融 K 线基座模型，AAAI 2026）：K 线 token 化与自回归概率预测的思路、开源项目的展示风格参考；
- [microsoft/qlib](https://github.com/microsoft/qlib)：端到端量化研究工作流的启发；
- 所有使用、讨论与贡献 CHS 的朋友。

## 📜 License & 免责声明

- 代码采用 [MIT License](LICENSE)；
- 本项目仅用于量化研究与技术交流，**不构成任何投资建议**；历史回测与仿真展示不代表未来收益；行情数据由使用者通过合规渠道自行准备，使用风险自负。
