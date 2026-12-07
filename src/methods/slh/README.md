# SLH · FLUX.1 Kontext 事后平滑轨迹缓存（SeaCache + PoSTCache）

[配置入口](../../../configs/methods/slh.yaml)继承团队的[基准配置](../../../configs/baseline.yaml)。完整设计思路与数学公式见 [`PLAN.md`](PLAN.md)，旧版早期均匀 K/V 池化实现保留在 [`backup_uniform/`](backup_uniform/)。

## 五条对比线速览

统一通过 `method.params.variant` 切换（命令行直接用 `--set method.params.variant=<名称>`）：

| 对比线 | `variant` | 核心机制 | 是否需离线校准 |
| :--- | :--- | :--- | :---: |
| **1. Baseline** | *(复用团队基准)* | 50 步全量推理 | 否 |
| **2. SeaCache + PoSTCache** | `seapost_base` | SeaCache 在线频域选锚 + 原版 PoSTCache 步号线性事后平滑重积分 | 否 |
| **3. 方案 A** | `plan_a` | 编辑重心加权 PVR 骨架（$K^{\text{edit}}$）+ 免调参编辑重心在线滑动/弹性落点 | 是（10 条一次完成） |
| **4. 方案 B** | `plan_b` | `SeaCache + PoSTCache` + 直流归一化跨步频谱传递比 $\tilde{G}_{k \mid b}(f)$ 门控回传 | 否 |
| **5. 方案 C** | `plan_c` | `SeaCache + PoSTCache` + $\sigma$-进度三锚点高阶事后插值 + 零 DiT 成本残差重校准 | 否 |

*(另支持 `plan_abc` 联合模式与 `seacache` 纯前向模式。)*

---

## 一、 方案 A 一次性离线校准（约 5 分钟，仅需跑一次）

在 RTX 4090 主机根目录运行（自动从 `manifest_full.jsonl` 中抽取 10 条与 `smoketest` / `subset` **完全不重叠**的跨类别样本，输出 ~22 KiB 标定文件）：

```bash
python -m src.methods.slh.calibrate --dataset kontext_bench --num-samples 10 --out src/methods/slh/profiles/kontext_pvr.json
```

*(若尚未生成该 JSON，`plan_a` 会自动回退到解析 $\sigma$-空间核并打印提示，不会报错崩溃。)*

---

## 二、 五条线快速运行命令（`smoketest` / `subset` 同参数）

### 1. 跑 `smoketest`（每组 10 条，快速验证与调对齐）
```bash
# Line 2: SeaCache + PoSTCache 基础拼接基线
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag seapost_base --set method.params.variant=seapost_base

# Line 3: 方案 A（精确锁死 16 步预算，免调阈值）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_a_b16 --set method.params.variant=plan_a --set method.params.budget_steps=16

# Line 4: 方案 B（纯在线，可直接共用相同 threshold 或用 replay_log 锁死与 Line 2 完全一致的刷新步）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_b --set method.params.variant=plan_b

# Line 5: 方案 C（纯在线，$\sigma$-进度三点高阶插值 + 残差免费重校准）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_c --set method.params.variant=plan_c
```

### 2. 跑 100 条子集与离线评测
将上述命令中的 `run_smoketest_infer.py` 替换为 `run_subset_infer.py`，随后运行对应评测：
```bash
python scripts/run_subset_eval.py --method slh --dataset kontext_bench --tag seapost_base
python scripts/run_subset_eval.py --method slh --dataset kontext_bench --tag plan_a_b16
python scripts/run_subset_eval.py --method slh --dataset kontext_bench --tag plan_b
python scripts/run_subset_eval.py --method slh --dataset kontext_bench --tag plan_c
```

---

## 三、 文件职责一览

| 文件 | 职责 |
| :--- | :--- |
| [`adapter.py`](adapter.py) | `Adapter` 主入口：统一调度 `seapost_base` / `plan_a` / `plan_b` / `plan_c` / `plan_abc` / `seacache`，管理跨步状态与 `before_sample` 清理。 |
| [`core.py`](core.py) | `ImageGrid`、`SeaFilter`（均值归一化探针 + DC 峰值归一化谱比）、编辑重心权重 `compute_edit_weights`、三类事后平滑函数及精确重积分 `reintegrate_interval`。 |
| [`pvr.py`](pvr.py) | `PVRProfile` 序列化、调度器时间权重 $\gamma_t$、贪心 PVR 选点、滑动窗口构建（A2-1）与弹性阈值自动二分标定（A2-2）。 |
| [`calibrate.py`](calibrate.py) | 方案 A 离线校准 CLI，流式构建 $K^{\text{edit}}$ / $K^{\text{full}}$ 与编辑重心 SEA 距离轨迹。 |
| [`PLAN.md`](PLAN.md) | 完整方案设计与数学推导文档。 |
| [`backup_uniform/`](backup_uniform/) | 旧版方案一（早期均匀 K/V 池化）的自包含备份。 |
