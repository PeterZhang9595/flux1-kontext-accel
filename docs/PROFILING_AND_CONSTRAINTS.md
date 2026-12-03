# 测速指标体系与性能开发约束 (`docs/PROFILING_AND_CONSTRAINTS.md`)

本文档定义 `flux1-kontext-accel` 项目的**三级分段测速体系**、**性能落盘格式**、**`StageProfiler` 插桩规范**以及**团队成员开发加速算法时必须遵守的性能与公平性约束**。

---

## 一、 核心设计原则

1. **零阻塞 CUDA 计时**：底层基于 `src/engine/profiler.py` 中的 `StageProfiler`（使用 `torch.cuda.Event(enable_timing=True)`），推理全程仅向 CUDA Stream 插入轻量 `Event.record()`，**禁止在去噪循环或阶段内部调用 `torch.cuda.synchronize()`**，只在整图提交完毕后的 `profiler.finalize()` 中执行**唯一一次同步**，确保不打断 GPU 算子异步发射队列、不破坏 `torch.compile` 图执行。
2. **I/O 与评测完全剥离测速路径**：
   - 源图优先走内存缓存（`source_image_mem_cache: true`），磁盘读图与 PNG 压缩落盘（`AsyncImageSaver` 后台线程）均在 `StageProfiler` 计时区间之外。
   - 画质评测（CLIP / DINOv2 / LPIPS / PSNR / SSIM）与 12B 推理进程**严格解耦**，杜绝显存争抢与峰值显存（`peak_vram_gb`）污染。
3. **两档测速隔离（全量保纯净、子集看细节）**：
   - **全量基准测速（`full`）**：强制仅开启 **L1** 顶层 4 阶段计时，保证零额外事件开销与全员绝对公平对比。
   - **子集深度剖析（`subset`）与冒烟（`smoketest`）**：自动开启 **L2 + L3**，记录去噪内部各子阶段耗时与逐步骤耗时曲线，用于定位瓶颈与拆解算法开销。

---

## 二、 三级测速指标定义与 YAML 开关

### 1. 三级计时层级划分

| 层级 | 采集位置 | 记录字段 | 说明 |
| :--- | :--- | :--- | :--- |
| **L1：端到端 4 阶段**（必选，全员统一） | `KontextEngine.generate()` | `timings_ms`:<br>- `total_ms`<br>- `encode_prompt_ms`<br>- `prepare_latents_ms`<br>- `denoise_ms`<br>- `vae_decode_ms`<br>- `ms_per_step` | 顶层 4 阶段之和严格对齐 `total_ms`，用于计算**端到端加速比**与**纯去噪加速比**。永远不与 L2/L3 嵌套子阶段混算。 |
| **L2：去噪进程拆分**（细粒度开关） | `KontextEngine.generate()` Stage 3 内部 | `denoise_breakdown_ms`:<br>- `denoise_setup_ms`（时间步构建、`calculate_shift`、`guidance` 准备） | 隔离去噪前准备与真正循环耗时。 |
| **L3：去噪步内阶段 + 逐步骤耗时**（细粒度开关） | `default_denoise_loop()`、`default_denoise_step()` 及成员自定义 `Adapter` | `denoise_breakdown_ms`:<br>- `denoise_dit_cond_ms`（主 DiT 前向）<br>- `denoise_dit_uncond_ms`（True CFG 前向）<br>- `denoise_scheduler_ms`（`scheduler.step`）<br>- `method_*_ms`（成员自定义额外开销，统一带 `method_` 前缀）<br>`step_timings_ms`: `list[float]`（长度 = 实际步数） | 分析步间耗时曲线（适配 Cache/跳步/动态 Token 裁剪）并量化「DiT 节省耗时 vs 算法引入的额外开销」。 |

### 2. 硬件与方法专属指标

- **`peak_vram_gb`**：单样本推理前调用 `torch.cuda.reset_peak_memory_stats(device)`，结束后读取 `torch.cuda.max_memory_allocated(device) / 1024**3`，汇报单图峰值与全集 `mean` / `max`。
- **`method_metrics`**：各成员通过 `BaseAdapter.after_sample(pipe, sample_meta)` 上报的自定义统计（如 `skipped_steps`、`cache_hit_rate`、`avg_token_keep_ratio`、`effective_nfe`）。

### 3. `configs/baseline.yaml` 测速开关规范

在 `configs/baseline.yaml` 的 `benchmark` 节点下约定以下三个独立开关：

```yaml
benchmark:
  stage_level_timing: true          # L1：顶层 4 阶段 + 端到端（默认开启，全量/子集/冒烟均开）
  denoise_breakdown_timing: false   # L2+L3：去噪内部各子阶段累计耗时（全量默认关，子集/冒烟脚本自动开启）
  step_level_timing: false          # L3：逐步骤耗时数组 step_timings_ms（全量默认关，子集/冒烟脚本自动开启）
  warmup_runs: 3                    # 正式测速前无计时预热次数
  measure_peak_vram: true           # 采集单图峰值显存
```

---

## 三、 性能数据落盘 Schema

每次实验在 `experiments/<exp_id>/` 下生成两份时间记录文件，与 `InferenceResult` 结构一一对应：

### 1. 单样本明细：`per_sample_perf.jsonl`（每张图一行，支持断点续跑追加）

```json
{
  "sample_id": "0000_00",
  "category": "local",
  "height": 1024,
  "width": 1024,
  "num_inference_steps": 50,
  "seed": 42,
  "timings_ms": {
    "total_ms": 11420.5,
    "encode_prompt_ms": 48.2,
    "prepare_latents_ms": 35.6,
    "denoise_ms": 11180.4,
    "vae_decode_ms": 156.3,
    "ms_per_step": 223.6
  },
  "denoise_breakdown_ms": {
    "denoise_setup_ms": 2.1,
    "denoise_dit_cond_ms": 10950.8,
    "denoise_dit_uncond_ms": 0.0,
    "denoise_scheduler_ms": 42.5,
    "method_token_prune_ms": 118.4,
    "method_cache_check_ms": 14.2
  },
  "step_timings_ms": [245.1, 241.3, 12.8, 12.6, 240.9],
  "peak_vram_gb": 34.28,
  "method_metrics": {
    "skipped_steps": 18,
    "cache_hit_rate": 0.36,
    "avg_token_keep_ratio": 0.62
  }
}
```

> 当 `denoise_breakdown_timing: false` 时，`denoise_breakdown_ms` 为 `{}`；当 `step_level_timing: false` 时，`step_timings_ms` 为 `[]`。

### 2. 数据集汇总：`perf_summary.json`（推理结束自动生成）

```json
{
  "exp_id": "20261202_203000__zyy__cache_v1__kontext_bench__subset",
  "experiment_name": "zyy_cache_v1",
  "dataset": "kontext_bench",
  "split": "subset",
  "num_samples": 100,
  "warmup_runs": 3,
  "timing_flags": {
    "stage_level_timing": true,
    "denoise_breakdown_timing": true,
    "step_level_timing": true
  },
  "stages_ms": {
    "total_ms":           { "mean": 6850.2, "median": 6810.0, "p95": 7120.4 },
    "encode_prompt_ms":   { "mean": 47.8,   "median": 47.5,   "p95": 52.1   },
    "prepare_latents_ms": { "mean": 34.9,   "median": 34.6,   "p95": 39.0   },
    "denoise_ms":         { "mean": 6612.4, "median": 6575.1, "p95": 6870.2 },
    "vae_decode_ms":      { "mean": 155.1,  "median": 154.8,  "p95": 162.3  },
    "ms_per_step":        { "mean": 132.2,  "median": 131.5,  "p95": 137.4  }
  },
  "denoise_breakdown_mean_ms": {
    "denoise_setup_ms":      { "mean": 2.1,    "ratio_of_denoise": 0.0003 },
    "denoise_dit_cond_ms":   { "mean": 6420.5, "ratio_of_denoise": 0.9710 },
    "denoise_scheduler_ms":  { "mean": 41.8,   "ratio_of_denoise": 0.0063 },
    "method_token_prune_ms": { "mean": 115.2,  "ratio_of_denoise": 0.0174 }
  },
  "mean_step_timings_ms": [244.5, 240.8, 12.9, 12.7],
  "peak_vram_gb": { "mean": 34.25, "max": 34.61 },
  "by_category_mean_ms": {
    "local":         { "total_ms": 6810.1, "denoise_ms": 6572.0 },
    "global":        { "total_ms": 6920.5, "denoise_ms": 6681.4 },
    "character_ref": { "total_ms": 6840.0, "denoise_ms": 6602.1 },
    "style_ref":     { "total_ms": 6895.3, "denoise_ms": 6655.8 },
    "text_editing":  { "total_ms": 6832.7, "denoise_ms": 6594.2 }
  }
}
```

> 注：`PIE-Bench++` 的 `by_category_mean_ms` 按三大编辑类别（`object_level` / `attribute_level` / `image_level`）分组统计。

---

## 四、 成员开发与测速公平性约束

为了保证所有成员的加速比与画质结果可复现、可公平横向比较，开发 `src/methods/<缩写>/` 时必须严格遵守以下约束：

### 1. 禁止破坏公平对比的硬性红线
- **禁止修改 `configs/baseline.yaml`**：所有方法配置只能放在 `configs/methods/<缩写>.yaml` 中通过 `_base_` 继承覆盖。
- **禁止改动随机数与种子逻辑**：必须沿用 `KontextEngine.make_generator()`（CPU Generator，`seed + sample_idx`），确保第 `i` 张样本在所有方法上的初始噪声张量逐比特一致。
- **禁止偷改分辨率或输出规格**：保持 `resolution_mode: "match_input_bucket"` 与 `max_area: 1048576` 一致（若方法内部在 latent 空间做多尺度/Token 裁剪，最终输出 `latents` 仍须还原到目标分桶分辨率）。
- **正式对比实验统一关闭 `torch.compile`**：个人方法配置（`configs/methods/<缩写>.yaml`）中**不得开启** `transformer.compile.enabled: true`。原因有二：① `kontext_bench` 启用 `match_input_bucket` 后包含多种长宽比分辨率桶，而预热仅覆盖 `1024×1024`，正式评测时不同分辨率桶（以及动态 Token 裁剪等变长序列算法）会反复触发重编译（recompile），严重污染测速结果；② `torch.compile` 属于与算法正交的通用图编译优化，统一关闭才能保证各成员加速比纯净反映算法本身收益。
- **禁止在 `generate` / `denoise_step` / `denoise_loop` 中做隐藏的 `torch.cuda.synchronize()` 或 `.item()` 频繁拉回 CPU**：这不仅会严重拖慢自身速度，还会破坏 `StageProfiler` 的无阻塞设计（若确实需要标量判断，尽量只在步边界执行并接受其真实耗时计入 `denoise_ms`）。

### 2. 状态管理与自定义打点规范
- **跨图状态必须在 `before_sample()` 清空**：任何跨时间步的 Feature Cache、KV Cache、Token Mask、步数计数器，必须在 `before_sample(self, pipe, sample_meta)` 中彻底重置（并调用 `super().before_sample(pipe, sample_meta)`），防止上一张图状态污染下一张图。
- **自定义子阶段打点统一使用 `ctx.profiler`**：
  - 成员在 `denoise_loop(ctx)` 或 `denoise_step(step_idx, t, ctx)` 中，若需记录自有算法耗时，统一使用：
    ```python
    if ctx.profiler is not None:
        with ctx.profiler.stage("method_token_prune_ms", category="denoise_breakdown"):
            ...
    ```
  - 自定义阶段名**必须以 `method_` 开头、`_ms` 结尾**，便于汇总脚本自动归类。
- **若重写了整个 `denoise_loop(ctx)`**：建议每步用 `ctx.profiler.step(step_idx)` 包裹，以便在子集剖析时同样产出 `step_timings_ms` 曲线；同时不要跳过 `after_sample()` 的方法统计上报。
- **禁止重写 `custom_generate()` 绕过 `StageProfiler`**：除非有不可替代的架构原因，否则不要使用 `custom_generate()` 逃生舱；若必须使用，仍须复用 `StageProfiler` 并严格对齐 L1 的 4 个阶段口径。

### 3. 运行环境与测速纪律
- **独占单卡串行测速**：在远程 RTX 4090 (48GB) 主机上跑正式基准（`subset` / `full`）时，必须独占 GPU、串行执行，禁止同时跑训练/评测/其他推理任务。
- **强制预热**：正式计时前必须经过 `warmup_runs: 3` 轮无计时预热（特别是使用 SageAttention/FlashAttention 或自定义 Triton Kernel 的方法，首次核函数初始化/JIT 编译耗时绝不能混入样本统计）。
- **加速比计算口径**：
  - $\text{E2E Speedup} = \frac{\text{Baseline Mean } \texttt{total\_ms}}{\text{Method Mean } \texttt{total\_ms}}$
  - $\text{Denoise Speedup} = \frac{\text{Baseline Mean } \texttt{denoise\_ms}}{\text{Method Mean } \texttt{denoise\_ms}}$
  - 同一方法在同一数据集、同一 `split` 下，与同 `split` 的锁定 Baseline 实验对比计算。
