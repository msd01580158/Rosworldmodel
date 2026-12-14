# 更新日志 / Changelog

本项目遵循[语义化版本](https://semver.org/lang/zh-CN/)（SemVer）。

## [0.1.0] - 2026-12-14

首个公开整理版本：在上游 Parvulus 训练/评测代码库基础上完成品牌重命名、
中文文档与教学训练脚本。

### Added

- 中文文档体系：`README.md`（重写，附英文摘要）、`REPRODUCIBILITY.md`（中文版）、
  `docs/quickstart.md`、`docs/training.md`、`docs/benchmark.md`、
  `docs/architecture.md`、`docs/modifications.md`。
- `examples/train_overfit.py`：单轨迹四头（action / video / self / change）流匹配
  教学训练脚本，含时间切分无帧重叠 train/val、实时指标与可视化产物。
- 合规与版本文件：`NOTICE`、`MODIFICATIONS.md`、`CHANGELOG.md`、`pyproject.toml`；
  `src/__init__.py` 增加 `__version__ = "0.1.0"`。
- `docs/benchmark.md` 记录阶段一 LIBERO 复验结果（24/24，上游 HF 推理包口径）。

### Changed

- 全量重命名为 Rosworldmodel（RWM）：
  `src/models/parvulus.py` → `src/models/rwm.py`、
  `ParvulusFlowModel` → `RwmFlowModel`、`ParvulusPolicy` → `RwmPolicy`、
  `ParvulusOutput` → `RwmOutput`；
  默认路径 `checkpoints/parvulus*` → `checkpoints/rosworldmodel*`、
  `runs/parvulus*` → `runs/rosworldmodel*`；
  conda 环境名 `parvulus` → `rosworldmodel`。
- `README.md`、`REPRODUCIBILITY.md` 改为中文主文档。

### Removed

- 上游 GitHub Pages 静态展示站（`docs/index.html`、`docs/.nojekyll`、`docs/static/`）。

### Attribution

- 派生自 Parvulus（https://github.com/aasivas/Parvulus ，Apache-2.0，
  Copyright 2026 Abdullah Ali Sivas, Peter Cho-Ho Lam, Zirui Zhou, Yong Zhang）。
  详见 `NOTICE`。
