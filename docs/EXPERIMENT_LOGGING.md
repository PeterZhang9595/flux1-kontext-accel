# 一页式实验记录与 `--tag` 命名规范 (`docs/EXPERIMENT_LOGGING.md`)

本文档面向共用同一台远程 `RTX 4090 (48GB)` 主机的四位成员（`zyy` / `lzx` / `slh` / `ljw`），统一约定 **`--tag` 命名规则** 与 **从推理到归档的一页式实验记录流程**。

---

## 一、 共享主机归档原则

1. **统一归档目录**：所有成员在同一台远程 4090 主机上运行时，推理与评测结果统一写入共享根目录 `experiments/`（若数据盘在别处，全员统一传 `--experiments-dir /data/experiments` 或将 `experiments/` 软链至该路径）。
2. **禁止手动改目录名**：目录名由 [scripts/exp_utils.py](../scripts/exp_utils.py) 自动生成为五段结构：
   ```text
   <YYYYMMDD_HHMMSS>__<method>__<tag>__<dataset>__<split>
   ```
   其中 `method`、`dataset`、`split` 会自动填入，**无需也不要在 `--tag` 中重复写**。
3. **大文件不入 Git**：`experiments/*` 已由 `.gitignore` 忽略，生成图与日志留在共享主机磁盘即可；若需把最终汇总表带回仓库或写报告，只拷出 `summary_*.md` / `summary_*.csv` 和精选拼图。

---

## 二、 `--tag` 命名规范

### 1. 推荐格式
```text
<机制/思路简称>_<关键超参1>[_<关键超参2>][_<版本/备注>]
```

### 2. 硬性字符规则（对齐 `sanitize_token`）
- **仅使用**小写字母、数字、单下划线 `_` 或短横线 `-`（`[a-z0-9_-]`）。
- **禁止使用**：双下划线 `__`（会与 `exp_id` 分隔符冲突）、空格、中文、斜杠 `/`、小数点 `.`（会被自动洗成 `_`）。
- **小数写法**：用 `p` 代替小数点或去掉小数点，如 `0.15` 写作 `0p15` 或 `015`；步数写 `s25`、比例写 `r0p6`。
- **禁止无意义命名**：不要使用 `test`、`v1`、`new`、`final`、`aaa` 这类隔天就看不懂改了什么的 tag。
- **不要重复元信息**：不要在 `--tag` 里再写 `zyy`、`kontext`、`subset`（`exp_id` 已有）。

### 3. 命名正反示例

| 场景 | ✅ 推荐 `--tag` | ❌ 避免使用 | 最终生成的 `exp_id` 示例 |
| :--- | :--- | :--- | :--- |
| Baseline 锁定基准 | `50steps` | `base_test` | `...__baseline__50steps__kontext_bench__subset` |
| 少步数 / 采样器 | `euler_s28` / `dpm_s20` | `28` / `fast` | `...__slh__euler_s28__kontext_bench__subset` |
| 特征/残差缓存 | `teacache_th0p15` | `cache_v2` | `...__zyy__teacache_th0p15__kontext_bench__subset` |
| Token 裁剪 / 局部编辑 | `spot_r0p5_w5` | `prune_new` | `...__lzx__spot_r0p5_w5__pie_bench_pp__subset` |
| 稀疏/量化注意力 | `sage_int8_k0p5` | `attn.0.5` | `...__ljw__sage_int8_k0p5__kontext_bench__subset` |
| 组合消融 | `teacache_th0p15_s30` | `zyy_subset_v3` | `...__zyy__teacache_th0p15_s30__kontext_bench__full` |

> **提示**：同一轮调参若同时跑 `kontext_bench` 和 `pie_bench_pp`（`--dataset all`），使用同一个 `--tag` 即可，两个数据集会自动落到不同子目录，便于后续按 tag 成对检索。

---

## 三、 一页式标准实验记录流程（4 步走）

> **前置检查**：先运行 `nvidia-smi` 确认远程 4090 空闲（**禁止多人同时占卡跑测速**），并确认已 `source weights/env.sh`。

### Step 1：跑推理并自动落盘性能日志
按开发阶段选择对应档位脚本（`smoketest` 10 条 → `subset` 100 条消融 → `full` 全量正式对比）：

```bash
# 示例：子集消融（双数据集各 100 条，自动开 L1+L2+L3）
python scripts/run_subset_infer.py \
  --config configs/methods/<缩写>.yaml \
  --tag <规范tag> \
  --dataset all
```
- 如需临时改某超参做快速消融，可直接加 `--set method.params.thresh=0.20`，**但务必同步改 `--tag`**（如 `--tag teacache_th0p20`）；`config_resolved.yaml` 会自动记录完整生效配置。
- 中途中断支持断点续跑：`--resume <exp_id>`（单数据集）。

### Step 2：跑离线画质评测（独立进程）
推理结束后，再运行对应档位的评测脚本（自动匹配同 `dataset` + `split` 下最新 Baseline 计算 PSNR / SSIM / LPIPS / CLIP-I / DINOv2，PIE-Bench++ 额外算 CLIP-T / D-CLIP / AspAcc-CLIP / BG-*）：

```bash
# 推荐带上 --tag，确保精确评测刚跑完的这一轮
python scripts/run_subset_eval.py \
  --method <缩写> \
  --tag <规范tag> \
  --dataset all
```

### Step 3：刷新共享汇总总表（+ 可选定性拼图）
每完成一轮有效消融或正式实验后，执行汇总脚本生成/刷新 Markdown 与 CSV 对比表：

```bash
# 1) 生成全局对比总表（输出 .md 和 .csv，含加速比、显存、全部画质指标及分类别明细）
python scripts/summarize_results.py \
  --dataset kontext_bench --split subset \
  --out experiments/summary_kontext_subset

python scripts/summarize_results.py \
  --dataset pie_bench_pp --split subset \
  --out experiments/summary_pie_subset

# 2) （可选）生成 Baseline vs 个人方法的并排对比拼图，便于人工肉眼检查画质
python scripts/make_grid.py \
  --exp-dirs experiments/<baseline_exp_id> experiments/<your_exp_id> \
  --num-samples 5 \
  --out experiments/grid_<缩写>_<tag>.png
```

### Step 4：归档整理与清理
- **有效实验**：保留完整 `experiments/<exp_id>/` 目录；如需在群里/周报同步，直接贴出 `exp_id` + `summary_*.md` 中的对应行即可。
- **跑崩/废弃的调试实验**：确认无用后及时 `rm -rf experiments/<废弃exp_id>`，避免堆积占用磁盘，也防止 `summarize_results.py` 总表被无效行刷屏。
- **严禁删除锁定 Baseline 实验目录**：所有成员的评测与加速比计算都依赖同 `split` 下的 `baseline` 目录。

---

## 四、 单次实验目录自动落盘清单速查

每次成功完成 Step 1 + Step 2 后，`experiments/<exp_id>/` 内会自动生成以下文件（无需人工手工抄数据）：

| 文件 / 目录 | 生成阶段 | 记录内容与用途 |
| :--- | :--- | :--- |
| `config_resolved.yaml` | Step 1 | 合并 `_base_` 和 `--set` 后的最终生效配置快照（100% 复现依据） |
| `exp_meta.json` | Step 1+2 | `exp_id`、`method`、`tag`、`git_commit`、GPU/CUDA 版本、起止时间、`baseline_exp_id` |
| `records.jsonl` | Step 1 | 每样本输入/输出路径、prompt、seed、分辨率、实际步数 |
| `per_sample_perf.jsonl` | Step 1 | 每样本 L1 四阶段耗时、L2/L3 去噪拆解、`step_timings_ms`、峰值显存、`method_metrics` |
| `perf_summary.json` | Step 1 | 全集与按类别的耗时 `mean/median/p95`、峰值显存 `mean/max`、去噪子阶段占比 |
| `images/`（及 `images_512/`） | Step 1 | 原生分辨率生成图（PIE-Bench++ 额外存 512×512 对齐图） |
| `per_sample_metrics.jsonl` | Step 2 | 每样本全部画质指标（用于定位最差样本做 bad-case 分析） |
| `metrics.json` | Step 2 | 全集 `overall` 与按类别 `by_category` 的画质指标均值及锁定评测骨干版本 |
