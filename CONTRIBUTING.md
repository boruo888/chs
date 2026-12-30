# 贡献指南 · Contributing to CHS

感谢你愿意一起完善 CHS！我们欢迎任何形式的贡献：新特征、新模型、更好的校准方法、回测规则、文档、Bug 修复。

## 开发环境

```bash
git clone <your-fork-url>
cd CHS系统   # 或你克隆后的目录名
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
# 可选：神经网络分支
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## 跑通最小流程

```bash
# 先用自己准备的少量日线数据（CSV/Parquet，格式见 data/README.md）冒烟
python -m chs import --src my_data/ --limit 200
python -m chs build
python -m unittest discover -s tests
```

> 本仓库不包含任何行情数据与数据下载代码，请勿在 PR 中提交行情数据或特定数据源的抓取脚本。

## 提交 PR 前请确认

1. `python -m unittest discover -s tests` 全绿；
2. 新增特征必须写进 `chs/features/engine.py` 的 `add(...)`，并带**中文名、分组、含义**；
3. 新特征只能用 t 日及之前的数据（禁止使用未来信息）；
4. 若改动模型或流程，请重新跑 `python -m chs train && python -m chs report`，并在 PR 描述里贴出样本外指标对比（RankIC / ICIR / 覆盖率 / 回测）；
5. 不要提交 `data/`、`models/`、`outputs/`、`*.html` 等大文件（已在 `.gitignore`）。

## 代码风格

- Python 3.10+，类型注解，模块 docstring 用中文说明「为什么」；
- 公开函数保持小而可测，纯逻辑（解析、指标、校准、合成）不依赖 IO；
- 日志用 `print(..., flush=True)` 或传入的 `log`，不要引入重型日志框架。

## 选题方向

见 [ROADMAP.md](ROADMAP.md)。如果你想做较大的改动，建议先开 Issue 说明动机与设计，再动手。

## 行为准则

参与本项目即表示同意遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。
