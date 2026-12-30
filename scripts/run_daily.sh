#!/usr/bin/env bash
# CHS 每日收盘后一键流程（Linux/macOS）
# 用法: bash scripts/run_daily.sh         全流程（导入→重建→重训线上折→报告）
#       bash scripts/run_daily.sh --fast  只导入 + 预测 + 报告
# 说明: 请先把当日/最新日线数据（CSV/Parquet，格式见 data/README.md）放到 data/incoming/
set -euo pipefail
cd "$(dirname "$0")/.."

python -m chs import --src data/incoming

if [[ "${1:-}" != "--fast" ]]; then
  python -m chs build
  python -m chs train --folds live
fi

python -m chs report
