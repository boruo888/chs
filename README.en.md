<div align="center">

# CHS — Cross-sectional Horizon System

**A self-built, open-source, probabilistic 10-day trend forecasting system for China A-shares.**

<div align="center">
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a> <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python"></a> <a href="tests/"><img src="https://img.shields.io/badge/tests-22%20passed-brightgreen" alt="Tests"></a> <a href="https://www.chinahs.net"><img src="https://img.shields.io/badge/Live%20Demo-www.chinahs.net-2563EB" alt="Live Demo"></a> <a href="#-community--wechat-group"><img src="https://img.shields.io/badge/WeChat-CHS%20Group-07C160?logo=wechat&logoColor=white" alt="WeChat"></a>
</div>

</div>

> Given the close of day *t*, CHS answers one question with calibrated uncertainty: for each tradable A-share, what is the probability distribution of its return over the **next 10 trading days**, what path is it likely to take, and how much drawdown should I budget for?
> Every number is validated out-of-sample (coverage, ranking power, direction accuracy).

![CHS architecture](assets/architecture.png)

中文文档：[README.md](README.md)

## 📰 News

- **[2026-12-31]** Docs revamp: live demo showcase (www.chinahs.net) + WeChat community QR added.
- **[2026-12-31]** Public repo `boruo888/chs` (MIT). No data-scraping code; market data is fully bring-your-own.
- **[2026-12-30]** CHS v0.1.0: β+α two-layer 10-day forecast, CQR conformal calibration, trend-shape language, TreeSHAP drivers, single-file HTML daily report.
- **[2026-12-30]** Live demo “CHS 仿真台” launched: [www.chinahs.net](https://www.chinahs.net).

## 🌐 Live Demo · www.chinahs.net

👉 **[https://www.chinahs.net](https://www.chinahs.net)** — browse CHS's 10-day probabilistic forecasts for 4,000+ A-shares, the market thermometer, and out-of-sample replay performance in your browser.

![CHS live demo](assets/site_home.png)

<div align="center">
<img src="assets/site_showcase.png" width="49%">
<img src="assets/site_signals.png" width="49%">
<br>
<img src="assets/site_picks.png" width="49%">
<img src="assets/site_performance.png" width="49%">
<br>
<sub>Showcase · Market signals · Top-30 picks · Replay / performance</sub>
</div>

> ⚠️ The site only displays CHS daily forecast output and a simulated “CHS Demo” ledger; it is not connected to any broker. Research only, not investment advice.

## Why CHS (and how it relates to open-source Kronos / Qlib)

CHS was built from scratch after long experience with two excellent open-source projects:

- **Kronos** (open-source foundation model for financial K-lines) showed us the value of treating K-line OHLCV as hierarchical discrete tokens and autoregressive pretraining on 12B+ records from 45 exchanges, with sampled future paths for probabilistic forecasting.
- **Qlib** showed us the value of a disciplined *end-to-end* research pipeline (data → factors → models → IC → backtest).

But both have gaps we wanted to fill:

| Gap | CHS's own answer |
| --- | --- |
| Qlib predicts 1-day cross-sectional rank only, no uncertainty | **β+α two-layer 10-day distribution**: market distribution + stock excess distribution, synthesized into an absolute distribution |
| Kronos' sampled paths provide probabilistic bands, with no finite-sample coverage guarantee | **Split-conformal (CQR) quantile calibration** + isotonic probability calibration: coverage is nominal and testable out-of-sample |
| Neither gives a plain-language "trend shape" | **Trend-shape language**: trend tier × path archetype (e.g. *steady uptrend · pullback after spike*) |
| Black-box models | **TreeSHAP drivers** for every forecast card + global gain importance |
| Heavy training infrastructure | Lightweight **CHSNet** (GRU + cross-sectional quantile heads) trains in ~2 minutes on a GTX 1080 Ti |
| Data plumbing is fragile | **BYO data**: a generic CSV/Parquet importer (per-symbol files or one long table, automatic board inference & calendar alignment) + aligned matrix cache + one-command CLI. This repository ships **no market data and no data downloader** |

## What you get for each stock (the 10-day forecast card)

- **P(up)**, P(> +5%), P(< −5%) over the next 10 trading days
- **80% / 50% return intervals** (conformal-calibrated) and median expected return
- **Median path** at +1/+3/+5/+10 days and a fan chart
- **Trend shape label**: trend tier × path archetype
- **Drawdown budget**: 50% / 90% quantiles of the maximum drawdown within 10 days
- **Top-3 SHAP drivers** in plain Chinese (e.g. 量价相关性 +0.42%，20日收益 +0.31%)
- **Market thermometer**: regime (attack / neutral / defend), breadth, volatility, limit-up ratio, market 10-day distribution

Out-of-sample results (3 walk-forward folds, 366 trading days): pooled RankIC **0.1384**, ICIR **0.79**, absolute direction accuracy **52.1%**, excess 80% coverage **82.6%** (after calibration), absolute 80% coverage **79.4%**, Top-30 backtest annualized **18.4%** vs equal-weight 16.9%. See the Chinese README for the full table and honest caveats.

## Quickstart

```bash
git clone https://github.com/boruo888/chs.git
cd chs
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pip install torch --index-url https://download.pytorch.org/whl/cu118   # optional, for CHSNet

python -m chs import --src my_data/   # ① import YOUR OWN daily bars (CSV/Parquet, see data/README.md)
python -m chs build                   # ② aligned panel + 67 features + sequence channels (~2.5 min)
python -m chs train                   # ③ 3 walk-forward folds + live fold (~3 min each on a 1080 Ti)
python -m chs predict                 # ④ latest 10-day forecast → outputs/*.csv / *.json
python -m chs report                  # ⑤ single-file HTML daily report → reports/
```

**Data is entirely bring-your-own.** You need daily bars with columns `date, open, high, low, close, volume, amount` (optional `name`), either one file per symbol (`000001.SZ.parquet/.csv`) or a single long table with a `code` column. Adjusted prices are recommended; add `real_close.json` if you also want real (unadjusted) prices for display/low-price filtering. Including `000300.SH` or `000001.SH` index bars is strongly recommended. Full schema: [data/README.md](data/README.md).

No GPU? add `--no-nn` to `train` (GBDT branch only).

## Repository layout

```
chs/            core package (data, features, labels, models, eval, forecast, report, cli)
assets/         README images (architecture diagram, live-demo screenshots, WeChat QR)
tests/          22 unit tests (import, ops, labels, calibration, distribution, backtest, shape)
docs/           methodology.md, architecture.md
.github/        CI workflow + issue templates
scripts/        example daily scripts
```

See [docs/methodology.md](docs/methodology.md) (Chinese) for the full methodology, evaluation protocol, and honest limitations.

## 💬 Community · WeChat Group

Welcome to the **CHS WeChat group** — scan the QR code below (add the contact and mention “CHS”) to join the discussion:

<div align="center">
<img src="assets/wechat_group.png" width="220" alt="CHS WeChat">
<br>
<sub>WeChat: scan to join the CHS group</sub>
</div>

## 🙏 Acknowledgements

- [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) — open-source financial K-line foundation model: K-line tokenization & autoregressive probabilistic forecasting ideas, and README presentation style;
- [microsoft/qlib](https://github.com/microsoft/qlib) — end-to-end quant research workflow inspiration.

## Disclaimer

CHS is a research project for quantitative research and technical exchange only. It is **not** investment advice. Historical performance does not guarantee future results. This repository ships no market data and no data-acquisition code; users are responsible for preparing their own data through compliant channels. Backtests ignore market impact and capacity constraints.
