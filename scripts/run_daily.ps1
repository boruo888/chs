# CHS 每日收盘后一键流程（Windows PowerShell）
# 用法：  pwsh -File scripts\run_daily.ps1          （全流程：导入→重建→重训→预测→报告）
#         pwsh -File scripts\run_daily.ps1 -Fast    （只导入 + 预测 + 报告，不重训）
# 说明：  请先把当日/最新日线数据（CSV 或 Parquet，格式见 data/README.md）放到 data/incoming/
#         若今天没有新数据，import 会沿用已有数据重新整理，不影响后续步骤。
param([switch]$Fast)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# 1) 导出自备日线数据（data/incoming/ → data/raw/）
python -m chs import --src data/incoming
if ($LASTEXITCODE -ne 0) { throw "import failed" }

if (-not $Fast) {
    # 2) 重建特征与序列通道
    python -m chs build
    if ($LASTEXITCODE -ne 0) { throw "build failed" }
    # 3) 滚动重训（评估折 + live 折；可用 --folds live 只重训线上折）
    python -m chs train --folds live
    if ($LASTEXITCODE -ne 0) { throw "train failed" }
}

# 4) 预测 + 日报
python -m chs report
if ($LASTEXITCODE -ne 0) { throw "report failed" }
