# 实验管理规范与批量运行脚本规划 (`scripts/TODO.md`)

> 当前状态：**实验目录结构、命名标准与三级 Python 脚本规划已对齐，待代码实现**。配套规范见 [docs/PROFILING_AND_CONSTRAINTS.md](../docs/PROFILING_AND_CONSTRAINTS.md) 与 [docs/EVAL_METRICS.md](../docs/EVAL_METRICS.md)。

---

## 一、 统一实验目录与命名规范（`experiments/`）

每次运行推理脚本均视作一次独立实验，产物统一归档于仓库根目录新建的 **`experiments/`** 文件夹下（后续同步在 `.gitignore` 中忽略大文件产物）：

### 1. 标准实验命名规则（`exp_id`）
```text
<YYYYMMDD_HHMMSS>__<method>__<tag>__<dataset>__<split>
```
- **示例**：
  - `20261202_203000__baseline__50steps__kontext_bench__subset`
  - `20261202_211500__zyy__cache_v1__pie_bench_pp__full`
  - `20261202_220000__lzx__prune_r05__kontext_bench__smoketest`
- **优势**：按目录名字典序即按时间先后排序，无需打开文件即可一眼识别「方法、实验版本标签、数据集、数据档位」，同时允许同一方法多次迭代调参而不互相覆盖。

### 2. 单次实验目录结构
```text
experiments/<exp_id>/
├── config_resolved.yaml      # 本次实验最终生效的完整配置快照（含 _base_ 继承合并与 CLI --set 覆盖）
├── exp_meta.json             # 实验元信息（exp_id, method, tag, dataset, split, git_commit, hardware, timing_flags, start/end time, baseline_exp_id）
├── records.jsonl             # 生成图片与原 Benchmark 的精确映射表（核心纽带，便于随时与原数据集对齐）
├── per_sample_perf.jsonl     # 单样本耗时明细（L1 + 可选 L2/L3，逐行追加支持断点续跑）
├── perf_summary.json         # 全数据集耗时汇总（含 overall 与按类别分组均值）
├── per_sample_metrics.jsonl  # 离线评测单样本指标明细（便于筛选最差案例做定性分析）
├── metrics.json              # 离线评测汇总结果（含 overall 与按 5 类 / 3 类分组汇总）
├── images/                   # 原生输出分辨率生成图（<sample_id>.png）
└── images_512/               # （仅 PIE-Bench++）双三次下采样至 512×512 的对齐副本（<sample_id>.png）
```

### 3. `records.jsonl` 映射关系契约（连接生成图与原 Benchmark）
每张生成图对应一行 JSON，确保离线评测脚本、拼图工具和人工复查无需猜路径：
```json
{
  "sample_id": "pie_0000",
  "sample_idx": 0,
  "dataset": "pie_bench_pp",
  "split": "subset",
  "category": "attribute_level",
  "manifest_path": "benchmarks/data/pie_bench_pp/manifest_subset.jsonl",
  "source_image_path": "benchmarks/data/pie_bench_pp/images/0000.png",
  "gen_image_path": "images/pie_0000.png",
  "gen_image_512_path": "images_512/pie_0000.png",
  "prompt": "Change the dog's color to white and add a red hat",
  "seed": 42,
  "height": 1024,
  "width": 1024,
  "num_inference_steps": 50
}
```

---

## 二、 三级 Python 脚本清单规划

底层提供统一的通用引擎脚本，并针对 **Smoketest / Subset / Full** 三档分别封装独立的 **Python 包装脚本**，自动锁定对应 `split` 与测速级别（避免人工传错参数导致全量误开 L3 或子集漏开 L2/L3）：

### 1. 通用核心脚本
- **`scripts/run_infer.py`**：
  - 统一推理与测速核心入口，支持 `--config`、`--dataset kontext_bench|pie_bench_pp`、`--split smoketest|subset|full`、`--tag`、`--resume <exp_id>`（断点续跑跳过 `records.jsonl` 中已完成样本）、`--set key=val`（命令行消融改参）。
  - 自动创建 `experiments/<exp_id>/`，保存 `config_resolved.yaml` 与 `exp_meta.json`，执行 `warmup_runs` 预热，异步落盘图片并输出 `records.jsonl`、`per_sample_perf.jsonl`、`perf_summary.json`。
- **`scripts/run_eval.py`**：
  - 统一离线评测核心入口，支持 `--exp-dir experiments/<exp_id>` 与 `--baseline-dir experiments/<baseline_exp_id>`（若未显式指定，可自动按同 `dataset` + 同 `split` 匹配最新锁定 Baseline 实验）。
  - 读取 `records.jsonl` 与原 `manifest_*.jsonl`，离线计算全部画质指标并写出 `per_sample_metrics.jsonl` 与 `metrics.json`（含 `overall` 与 `by_category`）。

### 2. 三档专用 Python 包装脚本（推荐日常使用）

| 档位 | 推理脚本 | 评测脚本 | 默认行为与测速开关 |
| :--- | :--- | :--- | :--- |
| **Smoketest**（各 10 条） | `scripts/run_smoketest_infer.py` | `scripts/run_smoketest_eval.py` | 支持 `--dataset kontext_bench\|pie_bench_pp\|all`（默认 `all` 依次跑两个数据集各 10 条），**开启 L1 + L2 + L3**，用于快速验证新算法与全流程跑通 |
| **Subset**（各 100 条均衡子集） | `scripts/run_subset_infer.py` | `scripts/run_subset_eval.py` | 跑 100 条类别均衡子集，**自动开启 L1 + L2 + L3**（输出 `denoise_breakdown_ms` 与 `step_timings_ms` 步间曲线），用于日常调参消融与瓶颈剖析 |
| **Full**（全量 1,026 / 700 条） | `scripts/run_full_infer.py` | `scripts/run_full_eval.py` | 跑完整官方测试集，**强制仅开 L1**（关闭 L2/L3 额外打点，保证最纯净端到端/去噪测速），用于最终正式打榜 |

### 3. 结果汇总与可视化脚本
- **`scripts/summarize_results.py`**：扫描 `experiments/`（支持按 `--dataset`、`--split` 筛选），对齐同 `split` 的 Baseline 自动计算端到端加速比与去噪加速比，一键导出含 `overall` 与 `by_category` 的 Markdown / CSV 对比总表。
- **`scripts/make_grid.py`**：给定若干 `sample_id` 与实验目录列表，通过各实验的 `records.jsonl` 自动拉取 `[源图 | Baseline | zyy | lzx | slh | ljw]` 横向拼接并标注耗时与关键指标，用于 PPT 与报告插图。

---

## 三、 现阶段成员本地单图调试方法

在批量脚本实装前，各位组员可直接通过 Python 调用 `KontextEngine` 验证算法：

```python
from src.engine import KontextEngine

engine = KontextEngine.from_config("configs/methods/zyy.yaml")  # 或 configs/baseline.yaml
engine.warmup(num_runs=1)

result = engine.generate(
    image="path/to/test.jpg",
    prompt="Change the car color to metallic red",
    sample_idx=0,
)
result.image.save("debug_zyy.png")
print(result.timings_ms, result.peak_vram_gb, result.method_metrics)
```
