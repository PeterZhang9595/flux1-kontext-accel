# 项目整体开发进度与待办事项 (`docs/TODO.md`)

> **给各位小组成员（`zyy` / `lzx` / `slh` / `ljw`）的重要提示：**
> 目前评测指标体系、三级测速规范与实验目录结构已经全部对齐固化（详见下方文档）。**Benchmark 数据管线（`benchmarks/`）、离线评测模块（`src/eval/`）、引擎细粒度测速增强（`src/engine/`）以及实验脚本（`scripts/`）即将按计划统一实现并合入 `main` 分支**。
> 现阶段大家仍只需在自己的个人分支与专属工作区（`src/methods/<缩写>/` 与 `configs/methods/<缩写>.yaml`）内开发加速算法，并严格遵守 [docs/PROFILING_AND_CONSTRAINTS.md](PROFILING_AND_CONSTRAINTS.md) 中的开发与测速约束。

---

## 一、 当前已完成部分

- [x] **团队统一 Baseline 参数确认与锁定**：
  - 目标测试硬件：`NVIDIA GeForce RTX 4090 (48GB)` · `Ubuntu 22.04`
  - 核心基准配置已固化于 `configs/baseline.yaml`（`bfloat16`、`offload_mode=none`、`steps=50`、`guidance_scale=2.5`、`match_input_bucket`、`seed=42`）。
  - 交互式可视化配置面板已保存于 `configs/baseline_config_panel.html`。
- [x] **核心推理底座与动态 Adapter 框架（`src/`）**：
  - `src/config.py`：支持 `_base_` 继承与点号覆盖的 YAML 配置加载器。
  - `src/engine/`：基于 `diffusers.FluxKontextPipeline` 的四阶段透明引擎 `KontextEngine` + 无阻塞 `StageProfiler` L1 分段计时与峰值显存统计。
  - `src/methods/`：零合并冲突的动态 `BaseAdapter` 接口，以及 `baseline`、`zyy`、`lzx`、`slh`、`ljw` 独立目录脚手架。
- [x] **协作、架构、测速与评测规范文档（`docs/`）**：
  - [docs/COLLABORATION.md](COLLABORATION.md)：分支规范、修改边界与提交流程说明。
  - [docs/DESIGN.md](DESIGN.md)：核心引擎设计与 Adapter 挂载机制详解。
  - [docs/PROFILING_AND_CONSTRAINTS.md](PROFILING_AND_CONSTRAINTS.md)：L1/L2/L3 三级测速体系、性能落盘 Schema 与成员开发公平性约束。
  - [docs/EVAL_METRICS.md](EVAL_METRICS.md)：Kontext-Bench 与 PIE-Bench++ 全部画质/编辑评测指标、骨干锁定、分辨率约定与分组汇报规范。

---

## 二、 已实装评测与实验模块（详细说明见各目录 `TODO.md` 与 `docs/`）

- [x] **核心引擎 L2/L3 细粒度测速增强（`src/engine/`、`src/methods/base.py`、`configs/baseline.yaml`）**：
  - 扩展 `StageProfiler` 与 `InferenceResult`，解耦输出 `timings_ms`（L1）、`denoise_breakdown_ms`（L2+L3）、`step_timings_ms`（L3 逐步骤数组）。
  - 将 `profiler` 透传至 `DenoiseContext`，并在 `configs/baseline.yaml` 中补充 `denoise_breakdown_timing` 与 `step_level_timing` 开关。
- [x] **Benchmark 与三级数据管线（`benchmarks/`）**：
  - 实现 `download_kontext_bench.py`、`download_pie_bench_pp.py`、`build_splits.py`（固化 `smoketest` 10 条 / `subset` 100 条均衡子集 / `full` 全量）与 `dataset.py`（源图内存缓存、异步 PNG 落盘、RLE Mask 解码）。
- [x] **离线画质与图像编辑评测模块（`src/eval/`）**：
  - 锁定 `CLIP ViT-L/14`、`DINOv2 ViT-B/14`、`LPIPS(alex)`，实现双数据集 `Accel vs. Baseline` 5 项保真度指标、`PIE-Bench++` 专属 `CLIP-T` / `D-CLIP` / `AspAcc-CLIP` / `1 - mask` 背景保持度，以及 `perf_aggregator.py` 性能汇总器。
- [x] **实验归档与三级 Python 运行脚本（`scripts/`、`experiments/`）**：
  - 建立 `experiments/<exp_id>/` 标准归档体系（含 `config_resolved.yaml`、`exp_meta.json`、`records.jsonl`、性能/指标明细与汇总及生成图）。
  - 实现 `run_infer.py`、`run_eval.py`，以及 `smoketest` / `subset` / `full` 三档 Python 包装脚本、`summarize_results.py` 与 `make_grid.py`。

> **下一步**：在 RTX 4090 (48GB) 机器上运行 `download_kontext_bench.py` 与 `download_pie_bench_pp.py` 准备数据，先跑通 `run_smoketest_infer.py` + `run_smoketest_eval.py` 验证 Baseline 与个人方法。
