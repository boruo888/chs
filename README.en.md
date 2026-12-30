# CHS — Cross-sectional Horizon System

**A self-built, open-source, probabilistic 10-day trend forecasting system for China A-shares.**

Given the close of day *t*, CHS answers one question with calibrated uncertainty:

> For each tradable A-share, what is the probability distribution of its return over the **next 10 trading days**, what path is it likely to take, and how much drawdown should I budget for?

## Why CHS (and how it relates to KiT / Qlib)

CHS was built from scratch after long experience with two excellent open-source projects:

- **KiT** showed us the value of *path* forecasting and probabilistic fan charts (generative diffusion / flow matching over candlestick sequences).
- **Qlib** showed us the value of a disciplined *end-to-end* research pipeline (data → factors → models → IC → backtest).

But both have gaps we wanted to fill:

| Gap | CHS's own answer |
| --- | --- |
| Qlib predicts 1-day cross-sectional rank only, no uncertainty | **β+α two-layer 10-day distribution**: market distribution + stock excess distribution, synthesized into an absolute distribution |
| KiT's path bands are sampled, with no finite-sample coverage guarantee | **Split-conformal (CQR) quantile calibration** + isotonic probability calibration: coverage is nominal and testable out-of-sample |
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

All predictions, the evaluation report and the methodology are reproducible from a single CLI.

## Quickstart

```bash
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
tests/          24 unit tests (parser, ops, labels, calibration, distribution, backtest, shape)
docs/           methodology.md, architecture.md
.github/        CI workflow + issue templates
scripts/        example daily scripts
```

See [docs/methodology.md](docs/methodology.md) (Chinese) for the full methodology, evaluation protocol, and honest limitations.

## Disclaimer

CHS is a research project for quantitative research and technical exchange only. It is **not** investment advice. Historical performance does not guarantee future results. This repository ships no market data and no data-acquisition code; users are responsible for preparing their own data through compliant channels. Backtests ignore market impact and capacity constraints.
