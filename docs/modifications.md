# 改动说明（中文版）

本文件是根目录 [MODIFICATIONS.md](../MODIFICATIONS.md) 的中文对照，逐项说明
Rosworldmodel v0.1.0 相对上游 Parvulus（commit `f4aaeca`）的改动。归属与版权
声明见 [NOTICE](../NOTICE)。

## 1. 全量重命名（不改算法逻辑）

- 项目名：`Parvulus` → `Rosworldmodel`（缩写 RWM）
- 模型文件：`src/models/parvulus.py` → `src/models/rwm.py`
- 类：`ParvulusFlowModel` → `RwmFlowModel`；`ParvulusOutput` → `RwmOutput`；
  `ParvulusPolicy` → `RwmPolicy`
- 默认路径：`checkpoints/parvulus*` → `checkpoints/rosworldmodel*`；
  `runs/parvulus*` → `runs/rosworldmodel*`；`/tmp/parvulus_verify_*` → `/tmp/rwm_verify_*`
- conda 环境名：`parvulus` → `rosworldmodel`

涉及文件：`train.py`、`policy.py`、`infer.py`、`evaluate.py`、`src/__init__.py`、
`src/models/__init__.py`、`src/models/rwm.py`、`src/dataset.py`、`src/text_encoder.py`、
`scripts/*.sh`、`environment.yml`，以及 `assets/projected_embeddings_libero_40.json` 内的 `checkpoint_source` 元数据路径。

## 2. 文档重写 / 新增

- `README.md`：重写为中文主文档，附英文摘要与上游归属声明
- `REPRODUCIBILITY.md`：翻译为中文，保留环境钉版与 MuJoCo 3.x 光照回归说明
- 新增 `docs/quickstart.md`、`docs/training.md`、`docs/benchmark.md`、
  `docs/architecture.md`、`docs/modifications.md`
- 新增 `CHANGELOG.md`、`pyproject.toml`（版本 `0.1.0`）、`NOTICE`、`MODIFICATIONS.md`

## 3. 新增功能

- `examples/train_overfit.py`：单轨迹四头（action/video/self/change）流匹配教学训练脚本，
  支持 LeRobot 格式单条轨迹、时间切分无帧重叠 train/val、实时写
  `metrics.jsonl` / `status.json` / `viz/step_N.png` 供课堂可视化。

## 4. 删除

- 上游 GitHub Pages 静态展示站：`docs/index.html`、`docs/.nojekyll`、`docs/static/`
  （替换为本项目的中文 Markdown 文档）。

## 5. 未改动

- `LICENSE`（Apache License 2.0 原文）
- `assets/action_scale.json` 动作尺度
- `requirements.txt`
- `src/action_utils.py`、`src/augment.py`、`src/t5_utils.py`
