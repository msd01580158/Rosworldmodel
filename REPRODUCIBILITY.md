# Rosworldmodel 可复现性与环境指南

> [!IMPORTANT]
> **关键复现声明**
> 本仓库的所有 LIBERO 评测与权重**必须在 Python 3.10.x、MuJoCo 2.3.7、NumPy 1.26.4 下运行**。
> 在 **MuJoCo 3.0+** 或 **NumPy 2.x** 下评测会触发上游渲染分布漂移，`libero_object` 成功率会从 **95% 跌到 0%**。

（本文译自上游 Parvulus 的 `REPRODUCIBILITY.md`，技术内容未改动，仅更新项目名与环境名。归属见 [NOTICE](NOTICE)。）

---

## 1. MuJoCo 3.x 的光照回归问题

在全新的 Linux 环境（例如自带 Python 3.12 的 Ubuntu 24.04）里直接 `pip install mujoco`，PyPI 会自动安装 `mujoco>=3.0.0`，导致灾难性失败：

### A. 高光着色管线重写
- **MuJoCo 2.3.7**：使用经典的非归一化 Phong 着色，环境光的高光反射会大范围漫射到地面和墙面。
- **MuJoCo 3.0+**：迁移到能量守恒的归一化 Blinn-Phong 着色，高光强度要乘以：
  $$\frac{\text{shininess} + 2}{2\pi}$$
- 在 `libero_object` 中，客厅墙面与地板使用了很低的 shininess（$\text{shininess} = 0.1$），该系数把高光反射强度压低约 **66.6%**（$\frac{2.1}{2\pi} \approx 0.334$），墙面亮度从 $Y \approx 165$ 降到 $Y \approx 113$。
- **失效模式**：视觉编码器是在 MuJoCo 2.3.7 上训练的。对模型而言变暗的墙面像被遮挡篮子的阴影，于是第 0 步就对着空气闭夹爪（“phantom grasp”），直接飞向篮子而完全忽略物体（**10 个任务全部 0%**）。

### B. sRGB 自动解压缩
- MuJoCo 3.0+ 对含 sRGB chunk 的贴图自动做 sRGB gamma 解压缩（$I^{2.2}$），破坏动态范围与食品包装的颜色（`alphabet_soup`、`cream_cheese`、`butter`）。

---

## 2. 系统依赖钉版

| 包 | 要求版本 | 原因 |
| :--- | :--- | :--- |
| **Python** | `3.10.x` | PyPI 上 `mujoco==2.3.7` 的预编译 wheel 只提供到 Python $\le$ 3.10 |
| **MuJoCo** | `2.3.7` | 与官方 LIBERO 训练环境和 OpenGL 着色管线一致 |
| **NumPy** | `1.26.4` (`<2.0.0`) | MuJoCo 2.3.7 与 Robosuite 1.4.1 的 C-ABI 需要 NumPy 1.x |
| **Robosuite** | `1.4.1` | LIBERO 操作任务的仿真框架 |
| **PyTorch** | `>=2.0.0` | 兼容 CUDA / XPU / CPU 执行 |

---

## 3. 已验证的安装方式

### 方案 A：Conda（推荐）

```bash
# 1. 克隆仓库
git clone https://github.com/msd01580158/Rosworldmodel.git
cd Rosworldmodel

# 2. 用已验证的 environment.yml 创建环境
conda env create -f environment.yml
conda activate rosworldmodel

# 3. 克隆 LIBERO（期望放在 ./LIBERO 或 ../LIBERO）
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git

# 4. 校验环境
python -c "import mujoco, numpy as np; print('MuJoCo:', mujoco.__version__); print('NumPy:', np.__version__)"
# 预期：
# MuJoCo: 2.3.7
# NumPy: 1.26.4
```

### 方案 B：Python 虚拟环境（`uv` / `venv`）

```bash
# 1. 安装 Python 3.10（可用 uv 或系统包管理器）
uv python install 3.10.14
uv venv venv310 --python 3.10.14
source venv310/bin/activate

# 2. 安装钉版核心依赖
pip install --upgrade pip
pip install "numpy==1.26.4" "mujoco==2.3.7" "robosuite==1.4.1" "gym==0.21.0" "bddl==1.0.1"

# 3. 安装 PyTorch 与 ML 依赖
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cu124  # 或 cpu
pip install transformers diffusers huggingface_hub opencv-python-headless matplotlib termcolor trimesh pyarrow pillow

# 4. 克隆 LIBERO（期望放在 ./LIBERO 或 ../LIBERO）
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
```

---

## 4. 评测复现命令

评测可在 **GPU 或 CPU** 上运行。代码默认按 4 个 worker 做多进程分片、设置 `MUJOCO_GL=egl`，并默认强制校验 Python 3.10 / MuJoCo 2.3.7 / NumPy 1.26.4（仅在特殊情况下用 `--allow_env_mismatch` 绕过）。

> 本仓库不附带训练好的权重文件。`checkpoints/rosworldmodel/step_80000.pt` 需按下文训练得到
> （或从上游作者处获取上游 Parvulus 对应权重）。

### 全量 400 次试验（4 suites × 10 任务 × 10 seeds）

```bash
# GPU（4 张卡或 1 卡 4 workers）
python evaluate.py \
  --checkpoint checkpoints/rosworldmodel/step_80000.pt \
  --output_dir outputs/eval_400_benchmark \
  --num_trials 10 \
  --num_workers 4

# CPU（4 个并行 CPU worker）
python evaluate.py \
  --checkpoint checkpoints/rosworldmodel/step_80000.pt \
  --output_dir outputs/eval_400_benchmark_cpu \
  --num_trials 10 \
  --num_workers 4 \
  --device cpu
```

### 快速 120 次试验（4 suites × 10 任务 × 3 seeds）

```bash
python evaluate.py \
  --checkpoint checkpoints/rosworldmodel/step_80000.pt \
  --output_dir outputs/eval_120_benchmark \
  --num_trials 3 \
  --num_workers 4
```

---

## 5. 已验证的基准目标

下表为原生 MuJoCo 2.3.7 下离散动作块执行（`C=8`）的已验证结果（来自上游 Parvulus 公布的 N=400 评测）：

| Suite | 试验数（$N$） | 离散执行（$C=8$） |
| :--- | :---: | :---: |
| **`libero_spatial`** | 100 | **93.0%** (93/100) |
| **`libero_object`** | 100 | **96.0%** (96/100) |
| **`libero_goal`** | 100 | **93.0%** (93/100) |
| **`libero_10`**（长程） | 100 | **80.0%** (80/100) |
| **总平均** | **400** | **90.5%** (362/400) |

---

## 6. 故障排查 FAQ

### Q1：为什么 `libero_object` 成功率为 0%？
**A**：你在用 MuJoCo 3.x。执行 `python -c "import mujoco; print(mujoco.__version__)"`，如果是 `3.x.x`，策略正遭受严重的高光域漂移。请在 Python 3.10 下降到 `mujoco==2.3.7`。

### Q2：为什么 `pip install mujoco==2.3.7` 报 "No matching distribution found"？
**A**：你在用 Python 3.11/3.12/3.13。DeepMind 只为 Python $\le$ 3.10 发布了 MuJoCo 2.3.7 的预编译 wheel。请创建 Python 3.10 环境（`conda create -n rosworldmodel python=3.10`）。

### Q3：为什么 Python 崩溃报 `ValueError: numpy.dtype size changed`？
**A**：你装了 NumPy 2.x。请降到 `numpy==1.26.4`。
