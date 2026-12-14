# 训练指南

本仓库提供两条训练路线：

1. **官方全量配方**（`train.py` + `scripts/`）：从零训练 LIBERO-40 策略，两阶段 WSD 学习率
   调度，多 GPU DDP + AMP + EMA。
2. **单轨迹教学脚本**（`examples/train_overfit.py`）：本项目新增，用一条 LeRobot 轨迹演示
   四头（动作 + 3 个辅助解码器）流匹配训练与时间切分，适合单卡/CPU 与课堂教学。

> 模型规模：策略本体 **9.90M** 参数（推理时只保留它）；训练时连同三个辅助解码器共
> **24.20M** 参数。

---

## 1. 数据准备

### 1.1 官方 LIBERO 数据集（训练 `train.py` 用）

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('physical-intelligence/libero', repo_type='dataset', local_dir='data/libero_hf')"
```

`LiberoDualViewChunkDataset`（`src/dataset.py`）期望的目录结构：

```
data/libero_hf/
├── meta/
│   ├── info.json         # 含 chunks_size 等
│   ├── tasks.jsonl       # {"task_index": ..., "task": "..."}
│   └── episodes.jsonl    # {"episode_index": ..., "length": ...}
└── data/
    └── chunk-000/episode_000000.parquet   # 列: image(PNG bytes), wrist_image(PNG bytes), actions(7维), task_index
```

每条样本构造为：`obs_t`（6 通道双视角）、`obs_next`（t+1 帧）、`obs_c`（t+4 前瞻帧）、
`actions_t`（8 步动作块）、`actions_c`（前瞻动作块）、`text`（任务指令）。

### 1.2 LeRobot 单条轨迹（教学脚本用）

`examples/train_overfit.py` 读取 LeRobot 风格的单条轨迹目录：

```
<data>/
├── meta/info.json                     # fps
├── meta/tasks.parquet                 # 任务指令
├── data/**/*.parquet                  # 含 action 列（7 维）
└── videos/observation.images.base_0_rgb/**/*.mp4
    videos/observation.images.left_wrist_0_rgb/**/*.mp4   # 缺失时回退为 agent 视角
```

---

## 2. 官方全量训练（两阶段 WSD）

### 2.1 试跑（合成数据，不需要数据集）

```bash
python train.py --synthetic_data --max_steps 5 --batch_size 2 --grad_accum_steps 1
```

### 2.2 Stage 1：从零训练（0 → 70,000 步）

```bash
bash scripts/train_from_scratch.sh [输出目录] [日志目录] [数据目录]
# 默认: checkpoints/rosworldmodel_stage1  runs/rosworldmodel_stage1  data/libero_hf
```

- 配方：4 GPU（`CUDA_VISIBLE_DEVICES`），微批 8，梯度累积 4 → 等效批量 128
- WSD：2k 步 warmup → 平台期到 50k → 余弦退火到 70k；峰值学习率 `2e-4`，最小 `1e-5`
- 损失权重：`act=1.0`、`consist=0.5`、`video=0.5`、`self=0.1`、`change=0.1`

### 2.3 Stage 2：深度循环退火（70,000 → 105,000 步）

```bash
bash scripts/train_extended_wsd.sh checkpoints/rosworldmodel_stage1/step_70000.pt
# 可选参数依次为: stage1权重 [输出目录] [日志目录] [数据目录]
```

- 从 70k 权重恢复，微热身到 `4e-5`，再退火到 `2e-6`
- `lambda_consist` 提到 `0.8`，开启 Polyak EMA（`beta=0.9995`）
- 峰值 checkpoint 通常出现在 **80,000 步**（`step_80000.pt`），实际可能落在 70k–105k 之间

### 2.4 一键端到端

```bash
bash scripts/reproduce.sh [数据目录] [stage1目录] [stage2目录]
```

依次跑 Stage 1、Stage 2 和 400 次试验评测。恢复训练可用 `train.py --resume <ckpt.pt>`。

---

## 3. 单轨迹教学训练脚本 `examples/train_overfit.py`

> 定位：**机制教学 / 课堂演示**——证明四头损失可以训练、train/val 划分无帧泄漏、
> 训练过程可实时可视化。**不是**泛化训练脚本（数据只有一条轨迹）。

### 3.1 运行

```bash
python examples/train_overfit.py \
  --data /path/to/lerobot_dataset \
  --steps 600 --log_every 100 --viz_every 200 \
  --out runs/teach_single_trajectory
```

常用参数：

| 参数 | 默认 | 说明 |
| :--- | :--- | :--- |
| `--data` | `data/ego_joint_smoke` | LeRobot 单轨迹目录 |
| `--steps` | `600` | 训练步数 |
| `--lr` | `5e-4` | AdamW 学习率 |
| `--aux` / `--no-aux` | 开 | 是否启用三个辅助解码器损失 |
| `--w_video` / `--w_self` / `--w_change` | `1.0` / `0.5` / `0.5` | 辅助损失权重（动作损失固定 1.0） |
| `--val_frac` | `0.2` | 尾部验证窗口比例 |
| `--init_from` | 空 | 可选 `.pt` 权重（`train.py` 的 checkpoint 或 state_dict） |
| `--device` | `auto` | `auto` / `cuda` / `cpu` |
| `--out` | `runs/teach_single_trajectory` | 输出目录 |

### 3.2 四头损失

对每个 8 步动作块窗口（归一化到 `[-1,1]`）：

- **action（流匹配）**：$z_\sigma=(1-\sigma)\epsilon+\sigma a$，预测 $v_t=a-\epsilon$，MSE；
- **video（下一帧流匹配）**：对 `obs_next` 加噪做同样流匹配，权重 `w_video`；
- **self（自重建）**：解码器从 skip 特征重建当前帧 `obs`，权重 `w_self`；
- **change（帧间变化）**：逐视角 `|next - obs|` 均值图（归一化到 `[0,1]`），权重 `w_change`。

此外每次 eval 都做一次**确定性 10 步 Euler** 动作块预测（`z` 从 0 出发），报告
`ode_mse`（验证集 ODE MSE）。

### 3.3 时间切分（无帧重叠）

窗口长度 `CHUNK=8`。验证集取尾部 `n_val = max(1, round(S * val_frac))` 个窗口；
训练集截止到 `val_start - CHUNK`，并留出 purge gap，保证**没有任何一帧同时出现在
训练窗口和验证窗口**。

### 3.4 产物

```
<out>/
├── metrics.jsonl          # 每行: meta / eval(train+val 各头损失, val_ode_mse, 动作块样本) / done
├── status.json            # 心跳: state / step / steps / pid / best_val_ode
├── config.json            # 参数与数据集信息
├── action_scale.json      # 该轨迹动作的 min/max（归一化参数）
├── viz/step_000000.png    # 3×2 面板: obs/下一帧 GT | self-recon/video 头 | change 预测/GT
├── policy_best.pt         # val ODE MSE 最优权重
├── policy_final.pt        # 最终权重
└── run_summary.json       # 汇总指标
```

`metrics.jsonl` / `status.json` / `viz/` 可直接对接课堂可视化界面。

### 3.5 教学要点（来自阶段一实测）

1. **过拟合验证机制有效**：阶段一 2000 步实验中，train action loss 2.59 → 0.075，
   说明四头流匹配训练流程正确；但 val ODE MSE 全程未改善（仅 9 个窗口且每步全批量更新，
   过拟合是预期现象）。
2. **视频头误差下限 ≈ 1.0 是架构事实**：`MultiScaleUNetDecoder.forward(skips, cond)`
   **不接收含噪隐变量**；流匹配的最优解退化为直接输出目标帧（`v_t = a - ε` 的预测
   不依赖 σ），残余误差为 $\mathbb{E}[\epsilon^2]=1$。这正是讲解「流匹配必须看到
   含噪样本」的绝佳反例。
3. **权重格式不互通**：`--init_from` 只能读本仓库 `RwmFlowModel` 结构的 `.pt`
   （如 `train.py` 的 checkpoint）。上游 Hugging Face 的 `aasivas/Parvulus`
   推理包（`parvulus-post/*.safetensors`）是另一套实现，state_dict 与本仓库不兼容。
4. **CPU 也能验证**：单轨迹 27 帧、3 步 CPU 冒烟实测通过（`--device cpu`，
   每步约 45 秒；GPU 下快得多）。

### 3.6 本机冒烟记录（2026-12-14）

在 `~/vla_sim_bridge/data/lerobot/local/ego_joint_smoke`（27 帧，7 维动作，fps=15）上：

```bash
python examples/train_overfit.py \
  --data ~/vla_sim_bridge/data/lerobot/local/ego_joint_smoke \
  --steps 3 --log_every 1 --viz_every 3 --device cpu --out /tmp/rwm_teach_verify
```

- 输出：`frames=27  action_dim=7`；切分 `train windows 0..8 (frames 0..15)` /
  `val windows 16..19 (frames 16..26), no frame overlap`
- `trainable params: 24.199 M`
- 3 步后 train action 1.8852 → 1.3756，val ODE MSE 1.9710 → 1.3081（仅冒烟，无统计意义）
- 产物 `metrics.jsonl`、`status.json`、`viz/step_000000.png`、`viz/step_000003.png`、
  `policy_final.pt`、`run_summary.json` 全部生成
