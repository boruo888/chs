## 这个 PR 做了什么

（一句话说明 + 关联 Issue）

## 类型

- [ ] 新特征 / 新模型
- [ ] 校准 / 评估 / 回测口径
- [ ] 数据 / 工程 / CLI
- [ ] 文档
- [ ] Bug 修复

## 验证

- [ ] `python -m unittest discover -s tests` 通过
- [ ] 若改动模型/特征：重新跑过 `python -m chs train` 并在下方贴出样本外指标对比（RankIC / ICIR / 覆盖率 / Brier / 回测）
- [ ] 未引入未来信息（说明特征用到的数据截止时间）
- [ ] 未提交 data/models/outputs 等大文件

| 指标 | 改动前 | 改动后 |
| --- | --- | --- |
| 汇总 RankIC | | |
| ICIR | | |
| 超额 80% 覆盖（校准后） | | |
| 绝对方向准确率 | | |
| Top30 年化 / 超额 | | |
