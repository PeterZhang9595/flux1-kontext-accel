# SeaSpot (`Route A`: `SLH plan_ab` + `SpotEdit+ Cond-Only` 条件图 KV 复用)

`seaspot` 是一个与 `spotedit` / `spotedit+` / `slh` 在代码与配置层面**完全解耦**的独立加速方法，通过 `method.name: "seaspot"` 动态加载，四套配置可各自独立运行、互不干扰：

- `configs/methods/spotedit.yaml`（`method.name: "spotedit"`）：原版 SpotEdit 基线
- `configs/methods/spotedit_plus.yaml`（`method.name: "spotedit"`）：SpotEdit+ 轻量增强
- `configs/methods/slh.yaml`（`method.name: "slh"`）：SLH 原始拷贝版（零改动）
- `configs/methods/seaspot.yaml`（`method.name: "seaspot"`）：Route A 融合方法 `SeaSpot`

---

## 一、 核心架构（时间维 + 空间维正交叠加）

1. **时间维（`SLH plan_ab`：M1–M5）**：
   - **M1 + M2**：自适应短前缀（`3..5` 步）+ ODE 步长权重 + 编辑显著图双核 `strict`/`elastic` PVR 锚点调度（50 步压缩至默认 `16` 个锚点，跳过 `34` 步 DiT 主干）。
   - **M3 + M4 + M5**：`Res-PoST` 3072 维残差空间闭环重积分 + `Tweedie-Recal` 零 NFE 锚点雅可比修正 + `Kriging-Gain` 双区域 MMSE 平滑增益。

2. **空间维（`Cond-Only` 条件图 KV 复用，零 VAE 选择器开销）**：
   - **`full` 前缀步**：前 `prefix_used` 步跑全序列，并在前缀尾步将 57 层 `FluxAttention` 中静态条件图 `image_latents` 的旋转后 `Key` 与 `Value` 切片（`.clone()` / 原位 `.copy_()`）缓存在 `CondKVCacheAttnProcessor` 中。
   - **`cond_only` 锚点步**：后续锚点只将 `[Text | TargetLatents]`（`4608` Token，100% 完整保留生成区、零 `Sparse` 裁剪、零 `SpotFusion` 混入、零 `FluxVAETokenJudge` 开销）送入 57 层 DiT，注意力计算时无缝拼接缓存的条件图 KV（削减约 **47.1%** 锚点序列算力，完整保留 `SLH` 锚点精度）。
   - **可控中段 KV 刷新**：当 `sigma` 相对上次缓存漂移达到 `cond_refresh_sigma_drift`（默认 `0.42`）且未超过 `max_cond_resets`（默认 `1`）时，自动在一次中段锚点做 `full` 刷新，兼顾低噪阶段的 `temb` 分布对齐。

---

## 二、 离线标定与运行命令

### 1. 共享离线标定文件（可选，未生成时自动回退至解析核）
```bash
python -m src.methods.slh.calibrate --dataset kontext_bench --num-samples 10 --edit-bg-floor 0.30 --out src/methods/slh/profiles/kontext_pvr.json
```

### 2. 四套方法独立运行示例（Smoketest / Subset）
```bash
# 1) SpotEdit 基线
python scripts/run_smoketest_infer.py --config configs/methods/spotedit.yaml --dataset kontext_bench --tag spotedit_base

# 2) SpotEdit+ 增强
python scripts/run_smoketest_infer.py --config configs/methods/spotedit_plus.yaml --dataset kontext_bench --tag spotedit_plus

# 3) SLH 原版 (plan_ab)
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag slh_plan_ab --set method.params.variant=plan_ab

# 4) SeaSpot Route A 融合默认版 (plan_ab + Cond-Only + max_cond_resets=1)
python scripts/run_smoketest_infer.py --config configs/methods/seaspot.yaml --dataset kontext_bench --tag seaspot_r1
```

### 3. 常见消融参数
```bash
# 纯零重置 Cond-Only（最大加速）
python scripts/run_subset_infer.py --config configs/methods/seaspot.yaml --dataset kontext_bench --tag seaspot_r0 --set method.params.max_cond_resets=0

# 关闭条件图 KV 复用（退化为纯 SLH 对照）
python scripts/run_subset_infer.py --config configs/methods/seaspot.yaml --dataset kontext_bench --tag seaspot_nocond --set method.params.enable_cond_kv_reuse=false

# 切换为 elastic 全集均值 16 步调度
python scripts/run_subset_infer.py --config configs/methods/seaspot.yaml --dataset kontext_bench --tag seaspot_elastic --set method.params.plan_a_mode=elastic

# 评测命令
python scripts/run_subset_eval.py --method seaspot --dataset kontext_bench --tag seaspot_r1
```
