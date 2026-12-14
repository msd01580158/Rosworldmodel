# 架构说明

Rosworldmodel 沿用上游 Parvulus 的 10M 级流匹配世界动作模型架构（参数约 9.90M，
推理时不含辅助解码器；辅助解码器结构见下）。核心实现位于 `src/models/rwm.py`。

## 1. 双视角视觉编码器（`DualViewEncoder`）

- 输入：`[B, 6, 256, 256]`，通道 0–2 为 agentview，3–5 为 wrist view，归一化到 `[-1, 1]`。
- 4 级卷积层级 `channel_mults=(1, 2, 2, 4)`、`base_channels=48`，每级 1 个 `FiLMResBlock2d`
  残差块（文本条件 `cond` 经 FiLM 调制特征）。
- 每个 stage 后接 `CVMixer` 做双视角交叉融合，输出混合特征 `f_mixed` 作为解码器 skip；
  再经 `AttnPool2d` 池化出每个 stage 4 个视觉 token，共 **16 个视觉 token**（`z_vis`）。

## 2. 动作块流匹配解码器（`ActionChunkTransformerDecoder`）

- 4 层 Transformer 解码器，`embed_dim=256`、8 头、4 层，输入 `[B, 8, 7]` 的含噪动作块 `z_σ`。
- 与 `z_vis` 做交叉注意力，文本条件与时间步 `sigma` 经 `TimestepMLP` 相加后做 FiLM 调制。
- 流匹配目标：`z_σ = (1-σ)·ε + σ·a`，预测速度场 `v_t = a - ε`（线性插值路径，σ∈[0,1]）。
- 推理：从噪声/零点出发做 10 步 Euler 积分得到归一化动作块，再按 `action_scale.json`
  反归一化为 7 维物理单位动作 `[dx, dy, dz, droll, dpitch, dyaw, gripper]`。

## 3. 三个可拆离辅助解码器（仅训练）

训练时对视觉 skip 特征与文本条件做多尺度 UNet 解码，推理时完全拆离（0 FLOP）：

| 解码器 | 输出通道 | 监督目标 |
| :--- | :---: | :--- |
| `video_decoder` | 6 | 下一帧 `I_{t+1}` 的流匹配速度场（`video_tau` 时间条件） |
| `self_decoder` | 6 | 从含噪/损坏帧去噪重建当前干净帧 `I_t` |
| `change_decoder` | 2 | 逐视角帧间变化幅度图 |

上游训练默认权重：`lambda_video=0.5`、`lambda_self=0.1`、`lambda_change=0.1`，
另有瞬时流一致性正则项 `lambda_consist=0.5`（Stage 2 提到 0.8）。

> 教学要点：`MultiScaleUNetDecoder.forward(skips, cond)` **不接收含噪隐变量**，
> 因此视频流匹配头的最优解退化为直接输出目标帧，残余误差存在 ≈1.0 的下限
> （见 [training.md](training.md)）。

## 4. KV-cache 加速（`OptimizedKVCacheModel`）

- 视觉编码只做一次，把各解码层交叉注意力的 K/V 预先算出并缓存。
- ODE 迭代中只做自注意力 + 查询投影 + SDPA，跨注意力不再重算。
- 对外仍是一个 `RwmPolicy` 接口；`policy.py` 在 `use_kv_cache=True` 时使用该快路径。

## 5. 数据管线

- 训练数据为 LeRobot 风格 LIBERO 数据集：parquet 中 `image` / `wrist_image`
  （PNG 字节）+ `actions`（7 维），配套 `meta/info.json`、`meta/tasks.jsonl`、
  `meta/episodes.jsonl`。
- `LiberoDualViewChunkDataset` 构造：当前帧 `obs_t`、下一帧 `obs_next`（视频损失）、
  前视帧 `obs_c`（一致性损失）、8 步动作块 `actions_t` 与 `actions_c`。
- `augment.py` 提供高斯噪声、色相偏移、黑块遮挡、平移、运动模糊等结构化损坏（用于自重建/去噪辅助目标）。
