# 核心推理引擎与 Adapter 架构设计说明 (`DESIGN.md`)

本文档说明 `src/` 目录下核心推理引擎（`KontextEngine`）的设计思路、对 `diffusers.FluxKontextPipeline` 的拆解改造点，以及个人加速方法适配器（`BaseAdapter`）与基础引擎之间的协作契约。

---

## 一、 设计目标：高内聚、低耦合、零侵入扩展

针对小组四人并行探索不同维度推理加速（`Attention`、`Transformer`、`Step/Scheduler`、`Cache`、`Pipeline Loop`）的场景，如果直接复制修改 `diffusers` 原生近 1100 行的 `pipeline_flux_kontext.py`，会导致两个严重问题：
1. **黑盒计时粒度太粗**：直接调用 `pipe(image, prompt)` 只能拿到端到端总时间，无法无损拆分 `T5/CLIP 文本编码`、`条件图 VAE 编码`、`50 步 DiT 去噪` 与 `VAE 解码` 各阶段耗时。
2. **多人代码严重耦合冲突**：浅层加速（换算子、开缓存）只需一行挂载，而深层加速（如动态裁剪非编辑区 Token、跳步早停）需要介入去噪循环。若没有统一的分层边界，所有人都必须去改同一份主干文件。

因此，`src/` 采用 **「模块化引擎底座 (`src/engine/`) + 动态无注册表适配器 (`src/methods/`)」** 的双层架构：
- **模型与权重生态 100% 复用 `diffusers`**：底层直接使用官方 `FluxKontextPipeline.from_pretrained(...)` 加载 `FLUX.1-Kontext-dev` 及其组件（`FluxTransformer2DModel`、`FlowMatchEulerDiscreteScheduler`、`AutoencoderKL`、`CLIP`、`T5`）。
- **执行流透明化拆解**：`KontextEngine` 将 `FluxKontextPipeline.__call__` 等价拆解为 4 个清晰的显式阶段，并在关键节点向 `BaseAdapter` 暴露钩子。

---

## 二、 `src/` 模块职责划分

```text
src/
├── config.py                 # 支持 `_base_` 递归相对路径继承与点号键值覆盖的轻量 YAML 加载器
├── engine/
│   ├── builder.py            # 负责实例化 FluxKontextPipeline，统一装配 Scheduler/VAE/Attention/内置Cache/显存策略/Compile
│   ├── kontext_runner.py     # 核心执行器 KontextEngine：管理种子、分辨率分桶、4阶段推理流水线与 Adapter 调度
│   └── profiler.py           # StageProfiler：基于 CUDA Event 的零阻塞分段计时器与峰值显存采集器
└── methods/
    ├── base.py               # 定义 DenoiseContext 数据结构、BaseAdapter 生命周期接口与 importlib 动态加载器
    ├── baseline/             # 纯净基准适配器（零额外开销，严格执行 configs/baseline.yaml）
    └── zyy / lzx / slh / ljw # 四位成员完全隔离的算法实现包（adapter.py + core.py）
```

---

## 三、 核心 Pipeline (`KontextEngine`) 的关键工程设计

### 1. 四阶段显式流水线拆解
在 `src/engine/kontext_runner.py` 中，单次推理被严格划分为以下 4 个计时阶段：
1. **`encode_prompt_ms`**：执行 CLIP Pooled 编码与 T5-XXL 序列编码（产出 `prompt_embeds`、`pooled_prompt_embeds`、`text_ids`）。
2. **`prepare_latents_ms`**：条件图按 `PREFERRED_KONTEXT_RESOLUTIONS` 分桶缩放、VAE 编码与 2×2 Patch Packing（产出静态条件 `image_latents` 与 `image_ids`，其首维标记为 `1`），同时使用确定性 `Generator` 采样初始高斯噪声 `latents`（`latent_ids` 首维为 `0`），并在序列维拼接 `latent_ids = cat([latent_ids, image_ids], dim=0)`。
3. **`denoise_ms`**：根据 `image_seq_len` 计算动态时间步偏移 `mu` 与 `timesteps`，调用 `scheduler.set_begin_index(0)` 消除 GPU→CPU 同步，执行 Flow-Matching 去噪循环：每步输入 `cat([latents, image_latents], dim=1)`，取前 `latents.size(1)` 个输出 token 送入 `scheduler.step`。
4. **`vae_decode_ms`**：执行 2×2 Unpack、逆缩放偏移、`vae.decode` 与图像后处理。

### 2. 修复原生 `FluxKontextPipeline` 的长宽比变形陷阱
原生 `FluxKontextPipeline.__call__` 在未显式传入 `height/width` 时，会默认令 `height = width = 1024`，即便输入的条件图是竖图（如 `672×1568`）也会输出正方形图片。
`KontextEngine.resolve_target_resolution()` 引入了 `resolution_mode: "match_input_bucket"`（已在 `baseline.yaml` 默认启用）：自动根据输入源图长宽比匹配最接近的 Kontext 官方训练分辨率桶，确保编辑前后图像比例严格一致。

### 3. 单次同步的 `CUDAEvent` 分段计时（零性能干扰）
如果在每一步或每个阶段之间调用 `torch.cuda.synchronize()`，会强制打断 CPU 异步算子发射队列并破坏 `torch.compile` 图执行。
`StageProfiler` 在推理过程中**仅向 CUDA 流插入轻量的 `Event.record()`**，全程零阻塞；直到整张图的 4 个阶段全部提交完毕后，才在 `profiler.finalize()` 中执行**唯一一次** `torch.cuda.synchronize()`，精确换算出 `total_ms`、`encode_prompt_ms`、`prepare_latents_ms`、`denoise_ms`、`ms_per_step` 与 `vae_decode_ms`。

### 4. 编译顺序与样本级确定性复现
- **`torch.compile` 后置原则**：在 `KontextEngine.from_config()` 中，执行顺序严格固定为：
  `build_base_pipeline(cfg)` → `adapter.setup(pipe, cfg)` → `maybe_compile_transformer(pipe, cfg)`。
  这样当成员在 `adapter.setup()` 中替换了自定义 `AttentionProcessor` 或融合了线性层后，`torch.compile` 编译的是最终改造后的模型结构。
- **样本独立随机种子**：第 `i` 张样本固定使用 `Generator(device="cpu").manual_seed(seed + i)`，保证不论全量运行、抽样调试还是断点续跑，同一 `sample_idx` 在 Baseline 与所有加速方法上的初始噪声张量 100% 逐比特一致。

---

## 四、 `BaseAdapter` 与 `KontextEngine` 的关系与交互契约

### 1. 动态按约定加载（消灭合并冲突）
`src/methods/base.py` 中的 `load_adapter(cfg)` 不维护任何全局字典，而是读取 `cfg["method"]["name"]`（例如 `"zyy"`），直接通过 `importlib.import_module("src.methods.zyy.adapter")` 动态查找 `Adapter` 子类。因此增加新方法对公共代码的侵入度为 **0**。

### 2. 完整生命周期调用时序

```mermaid
sequenceDiagram
    participant User as 调用方 / 测速脚本
    participant Engine as KontextEngine
    participant Builder as builder.py
    participant Adapter as Member Adapter (zyy/lzx/slh/ljw)
    participant Pipe as FluxKontextPipeline

    User->>Engine: KontextEngine.from_config(yaml)
    Engine->>Builder: build_base_pipeline(cfg)
    Builder-->>Engine: pipe (完成基础精度/Scheduler/Attn/VAE配置)
    Engine->>Adapter: Adapter(cfg) & adapter.setup(pipe, cfg)
    Note over Adapter,Pipe: 挂载自定义 Processor / Block Hook / Scheduler 等
    Engine->>Builder: maybe_compile_transformer(pipe, cfg)

    loop 每张测试图像 (sample_idx)
        User->>Engine: engine.generate(image, prompt, sample_idx)
        Engine->>Adapter: before_sample(pipe, sample_meta)
        Note over Adapter,Pipe: 重置跨步特征缓存与每图状态计数器
        Engine->>Pipe: Stage 1 & 2: encode_prompt + prepare_latents
        Engine->>Adapter: prepare_timesteps(...)
        alt Adapter 重写了 denoise_loop(ctx)
            Engine->>Adapter: denoise_loop(ctx)
            Adapter->>Pipe: 自定义多步循环（如动态裁剪 Token + 局部重算）
        else 使用引擎默认循环
            loop 每个 timestep t
                alt Adapter 重写了 denoise_step(i, t, ctx)
                    Engine->>Adapter: denoise_step(i, t, ctx)
                else 使用默认单步
                    Engine->>Pipe: default_denoise_step(i, t, ctx)
                end
            end
        end
        Engine->>Pipe: Stage 4: vae_decode
        Engine->>Adapter: after_sample(pipe, sample_meta)
        Adapter-->>Engine: 返回方法专属指标 (如 skipped_steps)
        Engine-->>User: InferenceResult (图像 + 分段耗时 + 显存峰值 + 方法指标)
    end
```

### 3. 五类加速方向的挂载位置速查表

| 加速改造部位 | 推荐在个人 `Adapter` 中重写的接口 | 说明 |
| :--- | :--- | :--- |
| **Attention 算子 / 稀疏注意力** | `setup(pipe, cfg)`（配合 `before_sample`） | 调用 `pipe.transformer.set_attn_processor(...)` 注入自定义 Processor；跨步注意力掩码可通过 `self.state` 在 Processor 与 Adapter 间共享。 |
| **Transformer 跳层 / 剪枝 / 量化** | `setup(pipe, cfg)` | 直接包裹/替换 `pipe.transformer.transformer_blocks[i]`、`single_transformer_blocks[i]` 或 `pipe.transformer.forward`。 |
| **Scheduler / 少步数非均匀采样** | 修改个人 YAML `scheduler` 或重写 `prepare_timesteps` / `setup` | 简单调参直接写 YAML；新采样器在 `setup` 中替换 `pipe.scheduler`；动态步长在 `prepare_timesteps` 返回 `(timesteps, steps)`。 |
| **特征缓存 (Feature / KV Cache)** | `setup(pipe, cfg)` + `before_sample` + `after_sample` | 内置缓存可直接改 YAML `cache`；自研缓存可在 `setup` 注册模块 Hook 或在 `denoise_step` 中控制跳步，并务必在 `before_sample` 中清空状态。 |
| **Pipeline 级动态 Token 裁剪 (如 SpotEdit)** | `setup` + `denoise_loop(ctx)` + `before_sample` | `ctx`（`DenoiseContext`）已打包好 `latents`、`image_latents`、`latent_ids`、`prompt_embeds`、`guidance` 等全部张量，直接在 `denoise_loop` 中实现自定义序列裁剪与还原逻辑即可。 |
