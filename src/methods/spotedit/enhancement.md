# SpotEdit+ 轻量增强设计说明 (`enhancement.md`)

本文档说明在 Phase 1 论文纯净基线（`spotedit`）之上新增的两项免训练轻量改进（统称 **`SpotEdit+`**），以及代码与配置层面的解耦方式，方便在 **Kontext-Bench** 与 **PIE-Bench++** 上进行 `baseline` vs `spotedit` vs `spotedit+` 的横向对比与单因素消融。

---

## 一、 原版 SpotEdit 基线的两大瓶颈

1. **全局/参考类编辑（Global / Style / Character Ref）的画质-速度两难**：
   - `Kontext-Bench` 中超过 50% 的样本属于 `global`、`character_ref`、`style_ref`，`PIE-Bench++` 也包含 `image_level`（换背景/换风格）。
   - 原版 SpotEdit 将「生成区 Token 复用」与「条件图 `image_latents` 跳过」强绑定：
     - 若强行对大面积编辑做局部复用（尤其使用 `LPIPS_kmeans` 或偏高阈值时），大量本应变化的区域会被 `velocity = (x_t - z_src) / sigma_t` 强拉回原图，导致风格迁移不彻底或人物参考崩坏；
     - 若判定全图都需重算（`n_edit == latent_n`），原版直接退回 `8704` 全序列计算，连同 **4096 个静态不变的条件图 Token** 一起每步重算 QKV 投影与 FFN，加速比跌回 `1.0x`。
2. **逐步骤重复运行 `SpotSelector` 与逐层重复切 RoPE 的额外开销**：
   - 在 50 步推理（`initial_steps=4, reset_steps=[13, 22, 31, 40]`）下，原版在全部 **42 个**非全量步都运行一次 VAE Decoder 前 3 层前向（最高达 `256×256` 分辨率特征图），且每步重新生成活跃索引与 Query RoPE 切片。实际上在同一个 Reset 区间内，编辑掩码高度稳定。

---

## 二、 SpotEdit+ 两项核心改进

所有新增逻辑均独立封装在 [`plus.py`](./plus.py) 中，不侵入 Phase 1 基线算子公式：

### 改进 1：「生成区裁剪」与「条件图 KV 复用」解耦 + 全局编辑自适应门控

1. **双判据全局编辑门控（`evaluate_global_edit_gate`）**：
   在区间评估步基于 `SpotSelector` 已算出的逐 Token 差异分数 $d \in \mathbb{R}^N$，在 GPU 上检查两项互补判据：
   - **面积占比判据**：活跃编辑 Token 占比 $\frac{N_{\text{edit}}}{N_{\text{latent}}} > \texttt{max\_edit\_ratio}$（默认 `0.65`）；
   - **底噪分位数判据**：全图差异分数的 25% 低分位数 $Q_{0.25}(d) > \texttt{global\_gate\_tau}$（默认 `0.12`，防止全图微调或 `LPIPS_kmeans` 强行二分类漏检）。
   - **区间动态重评估**：门控在每次 `reset_step` 后的区间首步重新评估——支持「前段全局构图/光照演化（`cond_only`） $\rightarrow$ 后段局部细节收敛（`sparse`）」的自然过渡。

2. **`Cond-Only` 解耦缓存模式（`step_mode = "cond_only"`）**：
   一旦门控触发（或 `n_edit == latent_n`）：
   - **生成区 100% 自由演化**：`latent_model_input = latents`（4096 个生成区 Token 全部进入 DiT，**零 `index_select`、零 `SpotFusion` 旧特征混入、零 `velocity` 原图拉回**），彻底保住全局/风格/参考类任务画质；
   - **条件图 100% 跳过计算**：4096 个静态 `image_latents` 继续跳过 QKV 投影与 FFN，在 57 层 [`SpotFusionAttnProcessor`](./attention.py) 内直接通过 `torch.cat([key, cond_k_cache], dim=1)` 拼接最近一次全量/Reset 步缓存的条件图 KV。
   - **收益**：即便在 100% 全图重绘样本上，DiT 输入序列仍从 `512 + 4096 + 4096 = 8704` 降至 `512 + 4096 = 4608`（**削减约 47.1% QKV/FFN 与 Attention Query 计算量，且零离散访存开销**）。

---

### 改进 2：Reset-Synced 区间级掩码复用 + 循环外预切片 RoPE 广播

1. **Reset-Synced 区间判定（`should_recompute_mask`）**：
   - 在 $T=50$（`initial_steps=4, reset_steps=[13, 22, 31, 40]`）下，仅在 **`step 4, 14, 23, 32, 41` 共 5 个区间首步**（刚完成全量推理、拥有全图最新 `x0_pred` 时）运行 `FluxVAETokenJudge` 更新 `IntervalExecPlan`；
   - 区间内部其余 37 个稀疏步直接复用当前区间的掩码与索引，将 **`SpotSelector` 开销直接削减 88.1%**（`42 次 -> 5 次`）。

2. **循环外一次性 RoPE 预切片与跨步广播（`precompute_full_rotary_emb` & `preslice_query_rotary_emb`）**：
   - 由于单张图像的 `text_ids` 与 `latent_ids` 在整个 50 步内恒定不变，[`adapter.py`](./adapter.py) 在去噪循环开始前调用一次 `transformer.pos_embed` 预算出完整 `(cos, sin)`；
   - 每次在区间首步生成 `IntervalExecPlan` 时，循环外一次性完成 `query_rotary_emb` 切片（`sparse` 模式用 `index_select`，`cond_only` 模式直接取零拷贝视图 `[:text_n + latent_n]`），并在整个区间的 `8~9 步 × 57 层 = 456~513` 次 Attention 调用中直接共享同一份切片张量。

---

## 三、 解耦设计与配置对照

| 维度 | `spotedit`（Phase 1 论文基线） | `spotedit+`（轻量增强版） |
| :--- | :--- | :--- |
| **配置文件** | [`configs/methods/spotedit.yaml`](../../../configs/methods/spotedit.yaml)（保持零改动） | [`configs/methods/spotedit_plus.yaml`](../../../configs/methods/spotedit_plus.yaml)（`_base_: "./spotedit.yaml"`） |
| **核心代码路径** | `core.py` + `selector.py` + `attention.py` (`full`/`sparse`) | 按开关挂载 [`plus.py`](./plus.py) + `attention.py` (`cond_only` 分支) |
| `decouple_cond_reuse` | `false` | `true` |
| `global_edit_gate` | `false` | `true` (`max_edit_ratio=0.65`, `q25 > 0.12`) |
| `reset_synced_select` | `false`（每步算 LPIPS，共 42 次） | `true`（仅区间首步算 LPIPS，共 5 次） |
| `preslice_rope_broadcast` | `false`（每步首层切 1 次，共 42 次） | `true`（每区间循环外预切 1 次，共 5 次） |

### 新增 `method_metrics` 遥测字段（自动写入 `per_sample_perf.jsonl`）

在保留 Phase 1 原有字段（`full_steps`、`sparse_steps`、`token_keep_ratio`、`total_seq_keep_ratio`）的基础上，新增：
- `cond_only_steps`：走 `Cond-Only` 全局解耦模式的步数（基线恒为 `0`）；
- `selector_evals`：单图实际执行 `SpotSelector` 的次数（基线为 `42`，`SpotEdit+` 为 `5`）；
- `global_gate_triggers`：单图触发全局编辑门控的区间数（`0 ~ 5`）。

---

## 四、 对比评测与消融命令速查

```bash
# 1. 跑 Phase 1 原版 SpotEdit 基线
python scripts/run_subset_infer.py \
  --config configs/methods/spotedit.yaml \
  --tag paper_th0p20_i4_r9 \
  --dataset all
python scripts/run_subset_eval.py --method spotedit --tag paper_th0p20_i4_r9 --dataset all

# 2. 跑 SpotEdit+ 完整版（改进 1 + 改进 2 全开）
python scripts/run_subset_infer.py \
  --config configs/methods/spotedit_plus.yaml \
  --tag plus_gate0p65_sync \
  --dataset all
python scripts/run_subset_eval.py --method spotedit --tag plus_gate0p65_sync --dataset all

# 3. 单因素消融示例 A：仅开改进 2（区间掩码复用 + 预切 RoPE），关闭全局门控
python scripts/run_subset_infer.py \
  --config configs/methods/spotedit_plus.yaml \
  --set method.params.decouple_cond_reuse=false method.params.global_edit_gate=false \
  --tag plus_sync_only \
  --dataset all

# 4. 单因素消融示例 B：仅开改进 1（条件解耦 + 全局门控），保持逐步骤判定
python scripts/run_subset_infer.py \
  --config configs/methods/spotedit_plus.yaml \
  --set method.params.reset_synced_select=false method.params.preslice_rope_broadcast=false \
  --tag plus_gate_only \
  --dataset all
```
