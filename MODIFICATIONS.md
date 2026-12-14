# 改动声明 / Modifications Notice

依据 Apache License 2.0 第 4(b) 条，本文件列出 Rosworldmodel 相对上游
[Parvulus](https://github.com/aasivas/Parvulus)（commit `f4aaeca`）的全部改动。
归属信息见 [NOTICE](NOTICE)。

## 修改 / Modified

以下文件做了品牌、标识符或路径重命名（`Parvulus*` → `Rosworldmodel` /
`Rwm*`、`parvulus` → `rosworldmodel`，未改变算法逻辑）：

| 文件 | 改动 |
| :--- | :--- |
| `src/models/parvulus.py` → `src/models/rwm.py` | 文件重命名；`ParvulusFlowModel`→`RwmFlowModel`、`ParvulusOutput`→`RwmOutput`、模块 docstring 品牌名 |
| `src/__init__.py` | 导入路径与导出名更新，新增 `__version__` |
| `src/models/__init__.py` | 导入路径与导出名更新 |
| `src/dataset.py` | docstring 品牌名 |
| `src/text_encoder.py` | docstring 品牌名 |
| `policy.py` | `ParvulusPolicy`→`RwmPolicy`、导入路径、默认权重路径 `checkpoints/rosworldmodel/` |
| `infer.py` | CLI 描述、默认权重路径、`RwmPolicy` |
| `evaluate.py` | CLI 描述、默认权重路径、`RwmPolicy`、环境校验提示 |
| `train.py` | 训练日志文案、`RwmFlowModel`、默认 `--output_dir`/`--log_dir` 路径 |
| `scripts/train_from_scratch.sh` | 注释、默认 `checkpoints/rosworldmodel_stage1` / `runs/rosworldmodel_stage1` |
| `scripts/train_extended_wsd.sh` | 注释、默认 Stage 1/2 路径与日志路径 |
| `scripts/reproduce.sh` | 默认 Stage 1/2 与日志路径 |
| `scripts/evaluate_paper_benchmarks.sh` | 注释、默认权重路径、日志文案 |
| `scripts/verify_reproduction_cpu.sh` | 注释、临时目录 `/tmp/rwm_verify_*`、日志文案 |
| `environment.yml` | conda 环境名 `parvulus` → `rosworldmodel` |
| `assets/projected_embeddings_libero_40.json` | `_metadata.checkpoint_source` 路径改为 `checkpoints/rosworldmodel/step_80000.pt`（仅元数据） |

## 重写 / Rewritten

| 文件 | 改动 |
| :--- | :--- |
| `README.md` | 重写为中文主文档（附英文摘要），补充上游归属、阶段一产出与复现说明 |
| `REPRODUCIBILITY.md` | 翻译/改写为中文，保留环境钉版与 MuJoCo 3.x 回归说明，路径/环境名更新 |

## 新增 / Added

| 文件 | 说明 |
| :--- | :--- |
| `NOTICE` | 上游归属、版权与修改声明 |
| `MODIFICATIONS.md` | 本文件（逐文件改动清单） |
| `CHANGELOG.md` | 语义化版本记录（v0.1.0） |
| `pyproject.toml` | 包元数据与版本号 `0.1.0` |
| `examples/train_overfit.py` | 单轨迹四头流匹配教学训练脚本（从阶段一教学版适配到 `RwmFlowModel` API） |
| `docs/quickstart.md` | 中文快速上手 |
| `docs/training.md` | 中文训练指南（含教学脚本与教学要点） |
| `docs/benchmark.md` | 中文评测与复现说明（含阶段一复验记录） |
| `docs/architecture.md` | 中文架构说明 |
| `docs/modifications.md` | 中文改动说明（本文件的对应版） |

## 删除 / Removed

| 文件 | 说明 |
| :--- | :--- |
| `docs/index.html` | 上游 GitHub Pages 展示页（含上游品牌/个人网页内容） |
| `docs/.nojekyll` | 上述静态站配套文件 |
| `docs/static/` | 上述静态站 CSS 与图片 |

## 保持不变 / Unchanged

- `LICENSE`（Apache License 2.0 原文）
- `assets/action_scale.json`
- `requirements.txt`
- `src/action_utils.py`、`src/augment.py`、`src/t5_utils.py`
