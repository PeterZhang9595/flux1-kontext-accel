# SLH · FLUX.1 Kontext 事后平滑轨迹缓存（SeaCache + PoSTCache）

[配置入口](../../../configs/methods/slh.yaml)继承团队的[基准配置](../../../configs/baseline.yaml)。完整设计思路与数学公式见 [`PLAN.md`](PLAN.md)，旧版早期均匀 K/V 池化实现保留在 [`backup_uniform/`](backup_uniform/)。

## 五条对比线速览

统一通过 `method.params.variant` 切换，**四条新线均严格使用 PoSTCache 的 PVR 机制锁死 `budget_steps`（默认 16 步，零阈值调参）**：

| 对比线 | `variant` | 锚点调度（严格同预算） | 事后平滑与校准 |
| :--- | :--- | :--- | :--- |
| **1. Baseline** | *(复用团队基准)* | 50 步全量 | 无 |
| **2. SeaCache + PoSTCache** | `seapost_base` | 原版全图静态 PVR（`K_full`） | SeaCache 残差提案 + 原版步号线性事后平滑 |
| **3. 方案 A** | `plan_a` | **编辑重心 PVR（`K_edit`）+ 编辑重心 SEA 在线滑动落点** | SeaCache 残差提案 + 原版步号线性事后平滑 |
| **4. 方案 B** | `plan_b` | 与 Line 2 **完全相同**的原版全图 PVR | **SEA 频谱演化门控事后平滑 $\tilde{G}_{k \mid b}(f)$** |
| **5. 方案 C** | `plan_c` | 与 Line 2 **完全相同**的原版全图 PVR | **$\sigma$-进度三锚点高阶插值 + 零 DiT 成本残差重校准** |

*(另支持 `plan_abc` 联合模式与 `seacache` 原版在线阈值模式。)*

---

## 一、 一次性离线校准（约 5 分钟，四条新线共用同一份标定文件）

在 RTX 4090 主机根目录运行（自动从 `manifest_full.jsonl` 中抽取 10 条与 `smoketest` / `subset` **完全不重叠**的跨类别样本，同时生成 `K_full` 与 `K_edit`）：

```bash
python -m src.methods.slh.calibrate --dataset kontext_bench --num-samples 10 --out src/methods/slh/profiles/kontext_pvr.json
```

*(若尚未生成该 JSON，会自动回退到解析 $\sigma$-空间核并打印提示，不会报错崩溃。)*

---

## 二、 五条线快速运行命令（`smoketest` / `subset` 同参数）

### 1. 跑 `smoketest`（每组 10 条，四条新线均严格 16 步，零阈值试参）
```bash
# Line 2: SeaCache + PoSTCache 基础拼接基线（原版全图 PVR，严格 16 步）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag seapost_base --set method.params.variant=seapost_base --set method.params.budget_steps=16

# Line 3: 方案 A（编辑重心 PVR + 编辑重心在线滑动落点，严格 16 步）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_a_b16 --set method.params.variant=plan_a --set method.params.budget_steps=16

# Line 4: 方案 B（与 Line 2 同锚点 + 频谱演化门控事后平滑，严格 16 步）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_b --set method.params.variant=plan_b --set method.params.budget_steps=16

# Line 5: 方案 C（与 Line 2 同锚点 + σ-进度高阶插值 + 残差免费重校准，严格 16 步）
python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag plan_c --set method.params.variant=plan_c --set method.params.budget_steps=16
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
