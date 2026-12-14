# Rosworldmodel（RWM）

> 一个 **9.9M 参数**的流匹配世界动作模型（World Action Model, WAM），面向双视角连续机器人操作（LIBERO）的**复现、教学与二次开发**。

**English summary**: Rosworldmodel (RWM) is a community fork and derivative of
[Parvulus](https://github.com/aasivas/Parvulus) (Apache-2.0), a compact 9.9M-parameter
flow-matching World Action Model for dual-view robot manipulation on LIBERO. This
`v0.1.0` release keeps the upstream training/evaluation/policy codebase under the
RWM name and adds Chinese documentation plus a single-trajectory teaching training
script. Attribution and per-file changes are in [NOTICE](NOTICE) and
[MODIFICATIONS.md](MODIFICATIONS.md).

---

> **上游归属与商标声明**
> 本项目派生自 [Parvulus](https://github.com/aasivas/Parvulus)（作者 Abdullah Ali Sivas,
> Peter Cho-Ho Lam, Zirui Zhou, Yong Zhang；Apache License 2.0）。
> 完整版权归属与改动声明见 [NOTICE](NOTICE) 与 [MODIFICATIONS.md](MODIFICATIONS.md)。
> `Parvulus` 为其原作者的项目名称与商标，本项目仅将其用于署名与学术引用，
> 不以该名称作为自有品牌对外发布。

---

## 特性亮点

- **9.90M 参数**（BF16 下约 19.8MB），推理阶段只启用策略本体，辅助解码器零开销拆离。
- **双视角输入**：256×256 的 agentview + wrist view（6 通道拼接），4 级卷积视觉层级 + 中间 CVMixer 跨视角融合。
- **连续动作块流匹配**：4 层 Transformer 动作块解码器（动作块 H=8），支持 8 步开环执行（`replan_stride=8`）与 KV-cache 加速。
- **三个可拆离辅助解码器**（仅训练时使用）：视频流匹配 $\mathcal{L}_{\text{video}}$、去噪自重建 $\mathcal{L}_{\text{self}}$、帧间变化 $\mathcal{L}_{\text{change}}$。
- **上游公开指标**（N=400，离散 C=8，LIBERO-40）：**90.5%**（362/400），从零训练、无预训练 VLM/视频骨干。
- **本项目新增**：中文文档体系、单轨迹四头教学训练脚本 `examples/train_overfit.py`、合规文件（NOTICE / MODIFICATIONS / CHANGELOG / 语义化版本）。

## 环境要求（重要）

> [!IMPORTANT]
> 评测 LIBERO **必须**使用 **Python 3.10.x、MuJoCo 2.3.7、NumPy 1.26.4**。
> MuJoCo 3.0+ 的光照着色变化会让 `libero_object` 从 95% 跌到 0%，详见
> [REPRODUCIBILITY.md](REPRODUCIBILITY.md)。

```bash
git clone https://github.com/msd01580158/Rosworldmodel.git
cd Rosworldmodel
conda env create -f environment.yml
conda activate rosworldmodel
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git   # 放到 ./LIBERO 或 ../LIBERO
python -c "import mujoco, numpy as np; print('MuJoCo:', mujoco.__version__); print('NumPy:', np.__version__)"
# 预期：MuJoCo: 2.3.7 / NumPy: 1.26.4
```

> 注：训练脚本 `train.py` 依赖 `torchrun`（随 PyTorch 安装）；不参与 LIBERO 评测时
> 可先用 `torch>=2.2` + `transformers` 跑 CPU 冒烟验证。

## 快速开始

### Python 策略 API

```python
import numpy as np
from policy import RwmPolicy

policy = RwmPolicy.from_pretrained(
    "checkpoints/rosworldmodel/step_80000.pt",
    device="cuda",          # 'cuda' / 'cpu' / 'xpu' / 'auto'
    replan_stride=8,        # 8 步动作块开环执行
    use_kv_cache=True,      # KV-cache 跨注意力加速（<10ms）
)

policy.reset("pick up the black bowl and place it on the plate")
for step in range(500):
    # agent_img / wrist_img: [256, 256, 3] uint8 RGB
    action = policy.step(agent_img, wrist_img)  # [7] float32: [dx,dy,dz,droll,dpitch,dyaw,gripper]
```

### 无数据 CPU 冒烟验证（训练 + 推理全链路）

```bash
bash scripts/verify_reproduction_cpu.sh
```

### CLI 延迟基准

```bash
python infer.py --benchmark --checkpoint checkpoints/rosworldmodel/step_80000.pt --num_iters 100
```

更多用法见 [docs/quickstart.md](docs/quickstart.md)。

## 训练

### 全量训练（官方两阶段配方）

需要 LIBERO 数据集与多 GPU（默认配方为 4 GPU、微批 8、梯度累积 4，等效批量 128）。

```bash
# 1. 下载数据集（LIBERO：1693 条示教 / 333,347 个 transition）
python -c "from huggingface_hub import snapshot_download; snapshot_download('physical-intelligence/libero', repo_type='dataset', local_dir='data/libero_hf')"

# 2. Stage 1：Warmup-Stable-Decay，0 -> 70,000 步
bash scripts/train_from_scratch.sh

# 3. Stage 2：深度循环退火，70,000 -> 105,000 步（峰值 checkpoint 通常落在 80,000 步）
bash scripts/train_extended_wsd.sh checkpoints/rosworldmodel_stage1/step_70000.pt

# 或一键端到端（Stage 1 + Stage 2 + 400 次试验评测）
bash scripts/reproduce.sh
```

合成数据快速试跑（无需数据集）：

```bash
python train.py --synthetic_data --max_steps 5 --batch_size 2 --grad_accum_steps 1
```

### 单轨迹教学训练（本项目新增）

`examples/train_overfit.py` 用**单条轨迹**讲清楚四头损失（action / video / self / change）、
时间切分不重叠的 train/val、以及「视频头误差下限 ≈ 1.0」这一架构现象，适合课堂教学与
单卡/CPU 验证训练机制（**不是**泛化训练脚本）。详见
[docs/training.md](docs/training.md#单轨迹教学训练脚本-examplestrain_overfitpy)。

```bash
python examples/train_overfit.py \
  --data /path/to/lerobot_dataset \
  --steps 600 --viz_every 200 --out runs/teach_ego_joint
```

## 评测与可复现 Benchmark

```bash
# 快速 120 次试验（4 suites × 10 任务 × 3 seeds）
python evaluate.py \
  --checkpoint checkpoints/rosworldmodel/step_80000.pt \
  --num_trials 3 --num_workers 4

# 完整 400 次试验（4 suites × 10 任务 × 10 seeds）
bash scripts/evaluate_paper_benchmarks.sh checkpoints/rosworldmodel/step_80000.pt 10
```

环境钉版、上游公布结果表、以及本项目的阶段一 LIBERO 复验记录（24/24）见
[docs/benchmark.md](docs/benchmark.md)。

> 本仓库**不包含**训练权重文件；`*.pt`、`checkpoints/`、`runs/` 已被 `.gitignore` 忽略。

## 文档索引

| 文档 | 内容 |
| :--- | :--- |
| [docs/quickstart.md](docs/quickstart.md) | 快速上手：安装、策略 API、CLI、冒烟 |
| [docs/training.md](docs/training.md) | 训练指南：官方两阶段配方 + 单轨迹教学脚本与教学要点 |
| [docs/benchmark.md](docs/benchmark.md) | 评测与复现：环境钉版、命令、结果与阶段一复验记录 |
| [docs/architecture.md](docs/architecture.md) | 架构说明：双视角编码器、动作块流匹配、辅助解码器、KV cache |
| [docs/modifications.md](docs/modifications.md) | 改动明细（相对上游） |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | 环境钉版与 MuJoCo 3.x 回归排查 |
| [CHANGELOG.md](CHANGELOG.md) | 版本记录 |
| [NOTICE](NOTICE) / [MODIFICATIONS.md](MODIFICATIONS.md) | 上游归属与 Apache-2.0 改动声明 |

## 仓库结构

```
Rosworldmodel/
├── assets/
│   ├── action_scale.json                    # 动作归一化边界 [-1, 1]
│   └── projected_embeddings_libero_40.json  # 预缓存的 256 维 T5 任务嵌入
├── docs/                                    # 中文文档
├── examples/
│   └── train_overfit.py                     # 单轨迹教学训练脚本（新增）
├── scripts/
│   ├── reproduce.sh                         # Stage 1 + Stage 2 + 400 次评测
│   ├── train_from_scratch.sh                # Stage 1 训练入口（0 -> 70k）
│   ├── train_extended_wsd.sh                # Stage 2 退火入口（70k -> 105k）
│   ├── evaluate_paper_benchmarks.sh         # 评测套件入口
│   └── verify_reproduction_cpu.sh           # CPU 冒烟测试
├── src/
│   ├── action_utils.py                      # 动作归一化 / 反归一化
│   ├── augment.py                           # 结构化物理损坏增强
│   ├── dataset.py                           # LiberoDualViewChunkDataset & collator
│   ├── text_encoder.py                      # 冻结 T5-small 编码器 + 投影头
│   ├── t5_utils.py                          # 嵌入的 base64 序列化 / 加载
│   └── models/
│       ├── __init__.py
│       └── rwm.py                           # RwmFlowModel & OptimizedKVCacheModel
├── evaluate.py                              # 统一基准评测入口
├── infer.py                                 # CLI 推理与延迟基准
├── policy.py                                # 高层 Python 控制 API（RwmPolicy）
├── train.py                                 # 统一训练入口
├── environment.yml / requirements.txt       # 钉版环境
├── REPRODUCIBILITY.md                       # 环境与光照回归指南
├── NOTICE / MODIFICATIONS.md / CHANGELOG.md
└── README.md
```

## 引用

使用本仓库时请引用上游工作：

```bibtex
@inproceedings{sivas2026parvulus,
  title={Parvulus: A 10M-Scale World Action Model for Robot Manipulation},
  author={Sivas, Abdullah Ali and Lam, Peter Cho-Ho and Zhou, Zirui and Zhang, Yong},
  booktitle={CoRL 2026 Workshop on The Action Gap: Large Generative Models Learn Rich Knowledge},
  year={2026},
  url={https://openreview.net/forum?id=VcS0dE1Aoz}
}
```

## 许可

[Apache License 2.0](LICENSE)。上游版权归属与修改声明见 [NOTICE](NOTICE) 与
[MODIFICATIONS.md](MODIFICATIONS.md)。
