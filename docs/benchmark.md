# 评测与可复现 Benchmark

## 1. 环境钉版（必须先确认）

LIBERO 评测**必须**在 **Python 3.10.x + MuJoCo 2.3.7 + NumPy 1.26.4** 下运行：
MuJoCo 3.0+ 的着色重写会让 `libero_object` 从 95% 跌到 0%。原因、安装步骤与 FAQ 见
[REPRODUCIBILITY.md](../REPRODUCIBILITY.md)。`evaluate.py` 启动时会做严格校验，
不满足会直接报错退出（可用 `--allow_env_mismatch` 改为仅警告）。

## 2. 评测命令

需要：钉版环境、LIBERO 仓库（`./LIBERO` 或 `../LIBERO` 或 `LIBERO_ROOT`）、
可用的权重 `checkpoints/rosworldmodel/step_80000.pt`（见 [training.md](training.md)）。

```bash
# 单任务快速检查（每个 suite 的 task 0，3 次试验）
python evaluate.py --checkpoint checkpoints/rosworldmodel/step_80000.pt \
  --suites libero_spatial --task_id 0 --num_trials 3 --num_workers 1

# 快速 120 次试验（4 suites × 10 任务 × 3 seeds）
python evaluate.py --checkpoint checkpoints/rosworldmodel/step_80000.pt \
  --num_trials 3 --num_workers 4

# 完整 400 次试验（4 suites × 10 任务 × 10 seeds）
bash scripts/evaluate_paper_benchmarks.sh checkpoints/rosworldmodel/step_80000.pt 10
```

常用参数：

| 参数 | 默认 | 说明 |
| :--- | :--- | :--- |
| `--checkpoint` | `checkpoints/rosworldmodel/step_80000.pt` | 权重路径 |
| `--suites` | `all` | `all` 或逗号分隔的 suite 名（`libero_spatial,libero_object,libero_goal,libero_10`） |
| `--task_id` | 无 | 只评测每个 suite 的某个任务（单任务冒烟） |
| `--num_trials` | `3` | 每任务试验次数（3→120 次，10→400 次） |
| `--num_workers` | `4` | 并行 worker 进程 / GPU 数 |
| `--device` | 自动 | `cpu` / `cuda` / `cuda:0` 等 |
| `--seed` | `42` | 评测随机种子 |
| `--output_dir` | `outputs/evaluation` | 输出目录 |
| `--allow_env_mismatch` | 关 | 环境不匹配时仅警告 |

输出：`<output_dir>/benchmark_summary.json`（各 suite 成功率与总成功率）、
`eval_shard_*.json`、`worker_*.log`。

执行方式为离散动作块 `C=8`（`replan_stride=8`）、10 步 ODE、`use_kv_cache=True`。

## 3. 上游公布的基准结果（已署名）

以下结果来自上游 Parvulus 的 N=400 验证（离散 C=8，原生 MuJoCo 2.3.7）：

| Suite | 试验数（$N$） | 成功率 |
| :--- | :---: | :---: |
| `libero_spatial` | 100 | 93.0%（93/100） |
| `libero_object` | 100 | 96.0%（96/100） |
| `libero_goal` | 100 | 93.0%（93/100） |
| `libero_10`（长程） | 100 | 80.0%（80/100） |
| **总平均** | **400** | **90.5%（362/400）** |

> 来源：Parvulus 上游 README（Apache-2.0，作者 Abdullah Ali Sivas 等）。详见
> [NOTICE](../NOTICE)。

## 4. 阶段一 LIBERO 复验记录（参考口径）

> **口径说明**：这是阶段一使用**上游 Hugging Face 推理包**（`aasivas/Parvulus`，
> 含 `eval_libero.py`）与 **Parvulus-Post** 权重做的复验，**不是**本仓库
> `evaluate.py` + `RwmFlowModel` 的结果（两套模型实现不兼容）。仅作为权重/链路真实性
> 的参考记录，并已按要求在此明确署名与口径。

- 日期：2026-12-14
- 硬件：本机 NVIDIA RTX 4000 Ada Laptop
- 范围：4 suites（`libero_spatial` / `libero_object` / `libero_goal` / `libero_10`）
  × 每 suite 任务 0、1 × 每任务 3 次试验 = **24 次试验**
- 结果：**24/24（100%）**
- 环境：`~/parvulus_libero_env`（复用 torch 2.10）+ `~/LIBERO`，`MUJOCO_GL=egl`
- 复验命令示例（上游 HF 推理包目录内）：

```bash
for suite in libero_spatial libero_object libero_goal libero_10; do
  for tid in 0 1; do
    MUJOCO_GL=egl PYTHONPATH=~/parvulus:~/LIBERO \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    ~/parvulus_libero_env/bin/python ~/parvulus/run_eval.py \
      --model_path ~/parvulus/parvulus-post --suite $suite --task_id $tid --num_trials 3
  done
done
```

## 5. 本机冒烟验证记录（本仓库代码，2026-12-14）

### 5.1 CPU 全链路冒烟（合成数据，无需权重/数据集）

```bash
bash scripts/verify_reproduction_cpu.sh
```

实测结果（RTX 4000 Ada Laptop 上以 CPU 运行，Python 环境 torch 2.10 / transformers 5.3）：

- Step 1：`train.py --synthetic_data` 跑 5 步，`24.20M trainable parameters`，
  正常保存 `final.pt`（EMA=True）
- Step 2：`infer.py --checkpoint .../final.pt` 输出 `(8, 7)` 动作块（233.63 ms）
- 输出：`[SUCCESS] All Rosworldmodel core pipelines verified end-to-end!`

### 5.2 教学脚本冒烟

见 [training.md §3.6](training.md#36-本机冒烟记录2026-12-14)（单轨迹 3 步 CPU 跑通，
四头损失与产物均正常）。

## 6. 权重说明

- 本仓库不包含权重；`checkpoints/`、`runs/`、`*.pt` 已在 `.gitignore` 中。
- 官方评测需要 `train.py` 训练得到的 `.pt` checkpoint（`step_80000.pt` 为通常的峰值点）。
- 上游 HF 仓库 `aasivas/Parvulus` 的 `parvulus-post/` 权重属于另一套实现，
  **不能**直接加载到本仓库的 `RwmFlowModel` / `RwmPolicy`。
