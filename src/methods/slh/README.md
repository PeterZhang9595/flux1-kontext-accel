# SLH · FLUX.1 Kontext 事后平滑轨迹缓存（v2：方案 A v2 / 新方案 B / 联合方案 AB）

[配置入口](../../../configs/methods/slh.yaml)继承团队的[基准配置](../../../configs/baseline.yaml)。完整设计复盘与数学推导见 [`PLAN.md`](PLAN.md)，早期均匀 K/V 池化实现保留在 [`backup_uniform/`](backup_uniform/)。

## 核心对比线速览（默认 `budget_steps = 16`，~`3.08×` 加速）

| 对比线 | `variant` | 锚点调度 | 事后平滑与一致性 |
| :--- | :--- | :--- | :--- |
| **1. Baseline** | *(复用团队基准)* | 50 步全量 | 无 |
| **2. SeaCache + PoSTCache** | `seapost_base` | 原版全图静态 PVR（`K_full`, `prefix=7`, 逆步长权重） | SeaCache 残差提案 + 原版步号线性平滑 |
| **3. 方案 A v2（进化版）** | `plan_a` | **M1**（自适应短前缀 `3..5` + ODE 步长权重）+ **M2**（`strict` 单图 16 步 / `elastic` 均步 16 / `static_pvr`） | 与 Line 2 相同的原版步号线性平滑（纯隔离调度收益） |
| **4. 新方案 B（替代旧 B/C）** | `plan_b` | 与 Line 2 **完全一致**的 16 个全图静态 PVR 锚点 | **M3**（`Res-PoST` 残差空间闭环重积分）+ **M4**（`Tweedie-Recal` 雅可比锚点修正）+ **M5**（`Kriging-Gain` 双区域 MMSE 增益），三者可独立开关 |
| **5. 联合旗舰 AB** | `plan_ab` | 方案 A v2（M1 + M2） | 新方案 B（M3 + M4 + M5） |

*(另保留 `seacache` 纯前向在线阈值模式用于基线对照。)*

---

## 一、 一次性离线标定与可选 M4 物理探针（RTX 4090）

### 1. 生成 v2 双区域速度核 + 3072 维残差核标定文件（~5 分钟，~55 KiB）
```bash
python -m src.methods.slh.calibrate --dataset kontext_bench --num-samples 10 --edit-bg-floor 0.30 --out src/methods/slh/profiles/kontext_pvr.json
```
*(旧版 `kontext_pvr.json` 仍向后兼容，但重跑一次可启用时间均值中心化修复、背景核 `kernel_bg` 与 3072-d 残差核 `kernel_res_*`。)*

### 2. 可选：1 分钟 2 图探针，直接量出 M4 (`Tweedie-Recal`) 的真实余弦对齐度与最优 $\alpha^\star$
```bash
python -m src.methods.slh.calibrate --dataset kontext_bench --num-samples 2 --probe-tweedie
```

---

## 二、 主对比与单因素消融命令（`smoketest` / `subset` 同参数）

### 1. 方案 A v2（主线一：M1 + M2 消融）
```bash
# 纯 M1 静态短前缀 + ODE 权重（单图严格 16 步，零在线探针）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_a_v2_static --set method.params.variant=plan_a --set method.params.plan_a_mode=static_pvr --set method.params.budget_steps=16

# M1 + M2 strict（自适应短前缀 + ODE 权重 + 修复滑窗，单图严格 16 步）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_a_v2_strict --set method.params.variant=plan_a --set method.params.plan_a_mode=strict --set method.params.budget_steps=16

# M1 + M2 elastic（自适应短前缀 + ODE 权重 + 跨样本弹性预算，全集均步 16.0）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_a_v2_elastic --set method.params.variant=plan_a --set method.params.plan_a_mode=elastic --set method.params.budget_steps=16
```

### 2. 新方案 B（主线二：M3 / M4 / M5 同锚点单因素消融 & 全开）
```bash
# 仅 M3 (Res-PoST: 3072-d 残差空间闭环 AdaLN 重积分)
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_b_m3_res --set method.params.variant=plan_b --set method.params.use_residual_smooth=true --set method.params.use_tweedie_recal=false --set method.params.use_kriging_gain=false

# 仅 M4 (Tweedie-Recal: Flow-Matching 雅可比零成本锚点修正)
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_b_m4_tweedie --set method.params.variant=plan_b --set method.params.use_residual_smooth=false --set method.params.use_tweedie_recal=true --set method.params.use_kriging_gain=false

# 仅 M5 (Kriging-Gain: 双区域 MMSE 平滑增益，速度空间)
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_b_m5_kriging --set method.params.variant=plan_b --set method.params.use_residual_smooth=false --set method.params.use_tweedie_recal=false --set method.params.use_kriging_gain=true

# 新方案 B 全开 (M3 + M4 + M5)
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_b_v2_full --set method.params.variant=plan_b --set method.params.use_residual_smooth=true --set method.params.use_tweedie_recal=true --set method.params.use_kriging_gain=true
```

### 3. 联合旗舰 `plan_ab`（进化版 A + 新方案 B）
```bash
# strict 模式（单图严格 16 步）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_ab_strict --set method.params.variant=plan_ab --set method.params.plan_a_mode=strict --set method.params.budget_steps=16

# elastic 模式（全集均步 16.0）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_ab_elastic --set method.params.variant=plan_ab --set method.params.plan_a_mode=elastic --set method.params.budget_steps=16
```

### 4. 子集 100 条推理与评测
将上述命令中的 `run_smoketest_infer.py` 替换为 `run_subset_infer.py`，然后运行：
```bash
python scripts/run_subset_eval.py --method slh --dataset kontext_bench --tag <tag_name>
```

---

## 三、 文件职责一览

| 文件 | 职责 |
| :--- | :--- |
| [`adapter.py`](adapter.py) | `Adapter` 主入口：调度 `seapost_base` / `plan_a` / `plan_b` / `plan_ab` / `seacache`，实现 M1 自适应短前缀、M2 对称滑窗与弹性配额、M3/M4/M5 独立开关与 `before_sample` 清理。 |
| [`core.py`](core.py) | `ImageGrid`、`SeaFilter`、编辑显著图 `compute_edit_salience`、权重融合 `compute_step_gain`、M3 `reintegrate_residual_interval` 与 M4 `apply_tweedie_recalibration`。 |
| [`pvr.py`](pvr.py) | `PVRProfile`（向后兼容旧版 JSON）、M1 `compute_temporal_weights(..., weight_mode="ode")` 与条件续选 `select_pvr_anchors`、M2 修复版 `calibrate_flex_threshold`、M5 `compute_kriging_gain`。 |
| [`calibrate.py`](calibrate.py) | 离线标定 CLI：时间均值中心化双核（速度 + 3072-d 残差）与可选 `--probe-tweedie` 物理验证探针。 |
| [`PLAN.md`](PLAN.md) | 完整 v1 复盘、v2 数学推导与消融设计文档。 |
| [`backup_uniform/`](backup_uniform/) | 旧版早期均匀 K/V 池化的只读备份。 |
