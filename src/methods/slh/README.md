# SLH · FLUX.1 Kontext 推理加速

[配置入口](../../../configs/methods/slh.yaml)继承团队的[基准配置](../../../configs/baseline.yaml)。默认使用 **方案二**，面向 RTX 4090 48GB，采用 BF16、batch 1、原生 SDPA、模型常驻 GPU 和 50 个去噪步。运行环境、模型和数据下载见[团队部署文档](../../../docs/SETUP_AND_DOWNLOAD.md)。

## 方法简述

SeaCache 在首个 Transformer block 的 attention 前取目标图的时间调制特征，对图像网格应用 SEA 频域滤波，累计相邻步的相对 L1 距离。距离达到阈值时刷新 Transformer blocks 的残差。复用步把上一次残差加到当前目标图嵌入，再通过当前时间步的输出层得到预测。**采样器在刷新步和复用步都执行更新**。

两种方案共享同一套 SeaCache 判定。下表给出默认 50 步、前期窗口长度 `k=10`、`force_refresh_step: null` 时的行为。

| 去噪步（从 1 开始） | 方案一 `uniform` | 方案二 `windowed` |
| --- | --- | --- |
| 1–10 | 刷新时对目标图 K/V 做 `2×2` AvgPool，保留完整参考图 K/V | 目标图与参考图 K/V 均做 `2×2` AvgPool |
| 11 | 强制刷新，使用全量注意力 | SeaCache 正常判断，刷新时使用窗口稀疏注意力 |
| 12–49 | SeaCache 正常判断，刷新时使用全量注意力 | SeaCache 正常判断，刷新时使用窗口稀疏注意力 |
| 50 | 强制刷新，使用全量注意力 | 强制刷新，使用全量注意力 |

第一步固定刷新。方案二跨过第 10 步后，若 SeaCache 判定复用，继续用已有残差，直到下一次自然刷新或末步。实际总步数取采样器时间序列的长度，末步规则也适用于短步数推理。

方案一在 softmax 前给每个池化 K 的分数加上 `log(n)`，其中 `n` 是实际合并的 token 数。完整块取 4，边界块按实际大小计数，文本和原分辨率参考图取 1。该修正补偿合并造成的权重损失，块内特征和位置仍由一个 token 近似。

## 方案二的窗口注意力

图像 Q 按 latent 网格的 `8×8` token 窗口分组。每组 Q 对以下 K/V 做同一次 softmax。

- 文本 K/V 全量保留。
- 目标图和参考图的本窗及相邻窗保留原始 K/V，相邻窗包含对角线方向，最多八个。
- 对每个目标图 Q 窗口，再从邻域以外的参考图窗口中选得分最高的两个，使用原始 K/V 替换对应的池化 K/V。若候选不足两个，则全部恢复。每层用归一化后、RoPE 前的整窗平均 Q 和整窗平均 K 做点积，按各头点积之和排序，所有头共享选择结果。参考图 Q 仍按空间邻域读取 K/V。
- 其余图像窗口做 `2×2` AvgPool。每块图像区域只以一种分辨率进入该窗口的注意力。
- 文本 Q 使用全量文本 K/V 和全图 `2×2` 池化后的图像 K/V。

K 在归一化后、RoPE 前池化，池化后的 K 使用实际参与平均的 token 中心坐标。局部 K 和全部 Q 保留原坐标。目标图和参考图尺寸不同时，按窗口中心的相对位置对齐。边缘窗口按实际覆盖的 token 取平均。

窗口索引按样本构建，池化坐标的 RoPE 按条件分支缓存。等长窗口合并为 SDPA 批次，在默认单图推理下每批最多 **16 个窗口并行**。注意力输出按原 token 顺序写回，目标 latent 与缓存残差保持原始形状。

两张图各有 `64×64` 个图像 token、文本有 512 个 token 时，前期每个 Q 读取 2,560 个 K/V。后期每个目标图 Q 读取的 K/V 数分别为角落 3,040、边缘 3,232、内部 3,520。每个参考图 Q 相应读取 2,944、3,136、3,424 个 K/V。两个完整远程窗口合计增加 `2 × (64 − 16) = 96` 个 K/V。全量注意力读取 8,704 个 K/V。单图耗时还包含投影、池化、块打分和 K/V 收集。

## 配置接口

下列字段都位于 `method.params`。CLI 用 `--set method.params.<字段>=<值>` 覆盖。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `pooling_mode` | `windowed` | `uniform` 为方案一，`windowed` 为方案二。旧配置省略该键时按 `uniform` 加载。 |
| `pool_early_steps` | `10` | 两种方案的前期窗口长度 `k`。`0` 关闭两种 K/V 加速，运行 SeaCache。 |
| `threshold` | `0.3` | SEA 特征累计相对 L1 的刷新阈值。比较同等刷新率时，在独立样本上校准阈值。 |
| `power_exp` | `2.0` | SEA 可分离功率谱的指数。 |
| `window_batch_size` | `16` | 方案二每次 SDPA 的窗口数上限。默认单图推理时即为单批最多并行的窗口数。 |
| `force_refresh_step` | `null` | 方案二可显式指定额外刷新步，步号从 1 开始。方案一开启池化时固定在 `k+1` 完成切换，显式值也必须为 `k+1`。 |
| `replay_log` | `null` | 可选的 `per_sample_perf.jsonl` 路径。使用同一数据集和 split，按 `sample_id` 读取 `method_metrics.refresh_steps`，并校验 seed、目标尺寸和总步数。模式固定的刷新步仍生效。 |
| `pool_reference` | `false` | 方案一默认保留完整参考图 K/V。设为 `true` 时也池化参考图，并按实际合并数修正其权重。 |

运行 K/V 池化要求使用标准 FLUX attention processor、原生 SDPA 和独立 Q/K/V 投影。团队基准配置关闭了模型内置缓存与 `torch.compile`。传入自定义 `joint_attention_kwargs` 时，适配器将该步交回引擎的原生流程。

## 运行入口

从仓库根目录运行以下命令。默认配置使用方案二。

```bash
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag two_stage_k10
python scripts/run_smoketest_eval.py --method slh --dataset kontext_bench --tag two_stage_k10
```

方案一使用同一份配置，显式切换 `pooling_mode`。

```bash
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag uniform_k10 --set method.params.pooling_mode=uniform
```

跑 100 条子集可使用 `scripts/run_subset_infer.py` 和 `scripts/run_subset_eval.py`，参数格式相同。评测脚本用同一数据集和 split 的 Baseline 结果计算 PSNR、LPIPS 等指标。预热、目录命名和结果归档见[实验记录规范](../../../docs/EXPERIMENT_LOGGING.md)。

Python 单图入口如下。切换到方案一时，可以给 `from_config()` 传入 `overrides=["method.params.pooling_mode=uniform"]`。

```python
from src.engine import KontextEngine

engine = KontextEngine.from_config("configs/methods/slh.yaml")
engine.warmup()
result = engine.generate(
    image="input.jpg",
    prompt="Change the color of the bicycle to red.",
    seed=42,
)
result.image.save("edited.png")
print(result.timings_ms, result.peak_vram_gb, result.method_metrics)
```

程序化回放时通过 `generate(sample_meta={"sample_id": "..."})` 提供日志里的样本 ID，并使用匹配的 seed、分辨率和步数。预热及未提供样本 ID 的调用使用在线判断。

## 代码接口和日志

| 文件 | 接口与职责 |
| --- | --- |
| [`adapter.py`](adapter.py) | `Adapter.setup(pipe, cfg)` 安装 processor。`before_sample(pipe, sample_meta)` 清理跨图状态。`denoise_step(step_idx, timestep, ctx)` 接收零基步号，返回采样器更新后的目标 latent，返回 `None` 时由引擎执行该步。`after_sample(pipe, sample_meta)` 返回统计。`teardown(pipe)` 恢复原 processor。 |
| [`attention.py`](attention.py) | `ImageGrid` 和 `PoolingLayout` 从图像 token 坐标生成池化与窗口布局。`PooledKVProcessor` 执行当前刷新步的注意力。 |
| [`core.py`](core.py) | `SeaFilter` 和 `relative_l1` 计算频域滤波及刷新判据。 |

`InferenceResult.method_metrics` 和 `experiments/<exp_id>/per_sample_perf.jsonl` 中的同名字段使用以下口径。所有步号均从 1 开始。

| 字段 | 含义 |
| --- | --- |
| `refresh_steps` | 由适配器实际执行 Transformer blocks 的步号，包含第一步和末步。 |
| `pooled_refresh_steps` | 使用 K/V 加速的刷新步，涵盖全图池化和窗口稀疏注意力。 |
| `windowed_refresh_steps` | 使用窗口稀疏注意力的刷新步，是 `pooled_refresh_steps` 的子集。 |
| `skipped_steps` | 复用缓存残差、跳过 Transformer blocks 的步数。 |
| `fallback_steps` | 交回原生引擎执行的步数。 |
| `refresh_ratio` | `(len(refresh_steps) + fallback_steps) / 实际执行的步数`。 |

`timings_ms.total_ms` 是单图端到端耗时，`timings_ms.denoise_ms` 是去噪耗时，`peak_vram_gb` 是单图峰值显存。冒烟及子集脚本还记录 `step_timings_ms`，可以结合刷新步号定位实际开销。完整 4090 模型的耗时和画质以正式运行结果为准。
