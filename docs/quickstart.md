# 快速上手

## 1. 安装

评测 LIBERO 请严格使用 Python 3.10.x + MuJoCo 2.3.7 + NumPy 1.26.4（原因见
[REPRODUCIBILITY.md](../REPRODUCIBILITY.md)）：

```bash
git clone https://github.com/msd01580158/Rosworldmodel.git
cd Rosworldmodel
conda env create -f environment.yml
conda activate rosworldmodel
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
python -c "import mujoco, numpy as np; print(mujoco.__version__, np.__version__)"
```

如果只做 CPU 冒烟或训练机制验证，有 `torch>=2.2`、`transformers>=4.30` 即可。

## 2. 权重文件

本仓库**不附带**权重。`checkpoints/rosworldmodel/step_80000.pt` 通过 `train.py`
训练获得（见 [training.md](training.md)），或向原作者获取上游 Parvulus 对应权重。

> ⚠️ 上游 Hugging Face 的 `aasivas/Parvulus` 推理包（`safetensors` 格式、
> `parvulus.py` 实现）与本仓库 `RwmFlowModel` 的 state_dict **不兼容**
> （encoder 与辅助解码器结构不同），不能直接加载。

## 3. Python 策略 API

```python
import numpy as np
from policy import RwmPolicy

policy = RwmPolicy.from_pretrained(
    "checkpoints/rosworldmodel/step_80000.pt",
    device="cuda",          # 'cuda' / 'cpu' / 'xpu' / 'auto'
    replan_stride=8,        # 8 步动作块开环执行
    use_kv_cache=True,      # KV-cache 跨注意力加速
)

policy.reset("pick up the black bowl and place it on the plate")

# agent_img / wrist_img: [256, 256, 3] uint8 RGB
for step in range(500):
    action = policy.step(agent_img, wrist_img)  # [7] float32
    # 动作顺序: [dx, dy, dz, droll, dpitch, dyaw, gripper]
```

`RwmPolicy` 默认 `flip_convention=True`（对 Robosuite/LIBERO 相机图像做
`[::-1, ::-1]` 翻转）；自定义机器人相机若不采用该约定，可传 `flip_convention=False`。

预缓存的 LIBERO-40 任务嵌入位于 `assets/projected_embeddings_libero_40.json`，
命中缓存时无需加载 T5 即可出动作。

## 4. CLI 推理与延迟基准

```bash
# 单次预测
python infer.py \
  --checkpoint checkpoints/rosworldmodel/step_80000.pt \
  --instruction "pick up the black bowl and place it on the plate"

# 延迟基准
python infer.py --benchmark \
  --checkpoint checkpoints/rosworldmodel/step_80000.pt \
  --num_iters 100 --device cuda

# 可指定图像
python infer.py --checkpoint ... --image_agent agent.png --image_wrist wrist.png
```

## 5. 无数据 CPU 冒烟验证

不下载数据集、不需要权重，在 CPU 上以合成数据跑 5 步训练并用产出的 `final.pt`
做一次 CLI 推理：

```bash
bash scripts/verify_reproduction_cpu.sh
```

看到 `[SUCCESS] All Rosworldmodel core pipelines verified end-to-end!` 即通过。

## 6. 训练与评测入口

- 训练：见 [training.md](training.md)（官方两阶段 WSD 配方 + 单轨迹教学脚本）
- 评测：见 [benchmark.md](benchmark.md)（`evaluate.py` 与复现说明）
