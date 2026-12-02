# 画质与编辑评测模块规划 (`src/eval/TODO.md`)

> 当前状态：**指标体系与骨干模型已锁定，待代码实现**。详细数学定义与分组规范见 [docs/EVAL_METRICS.md](../../docs/EVAL_METRICS.md)，测速与落盘规范见 [docs/PROFILING_AND_CONSTRAINTS.md](../../docs/PROFILING_AND_CONSTRAINTS.md)。

---

## 一、 核心设计原则

1. **推理与评测进程完全解耦**：
   - 推理阶段只管生图、计时与写入 `experiments/<exp_id>/records.jsonl` 和 `per_sample_perf.jsonl`，绝不在 12B 推理进程内加载 CLIP / DINOv2 / LPIPS，避免显存争抢与峰值污染。
   - 评测阶段作为独立离线脚本读取 `experiments/<exp_id>/`，可随时复测或对已有实验追加分析而无需重跑推理。
2. **统一评测模型骨干锁定**：
   - **CLIP**：`openai/clip-vit-large-patch14`（`CLIP ViT-L/14`，用于 `CLIP-I`、`CLIP-T`、`D-CLIP`、`AspAcc-CLIP`）
   - **DINO**：`facebook/dinov2-base`（`DINOv2 ViT-B/14` 余弦相似度）
   - **LPIPS**：`lpips.LPIPS(net="alex")`
3. **分辨率严格对齐**：
   - `Accel vs. Baseline`（两个数据集）：统一在**原生输出分辨率**（1024×1024 / 分桶分辨率）计算。
   - `PIE-Bench++` 涉及原图与 RLE `mask` 的指标：将生成图经 **Bicubic 下采样至 512×512** 对齐后计算。

---

## 二、 模块文件拆分规划 (`src/eval/`)

```text
src/eval/
├── TODO.md                   # 本规划说明（实现完成后更新为 README.md）
├── __init__.py
├── backbones.py              # [待实现] 统一加载并管理 CLIP ViT-L/14、DINOv2 ViT-B/14、LPIPS (alex)（支持 batch GPU 推理）
├── fidelity_metrics.py       # [待实现] 同种子 Accel vs. Baseline 保真度：PSNR ↑、SSIM ↑、LPIPS(alex) ↓、CLIP-I ↑、DINOv2 ↑
├── pie_metrics.py            # [待实现] PIE-Bench++ 专属指标：CLIP-T ↑、D-CLIP ↑、AspAcc-CLIP ↑、Masked(1-mask) BG-PSNR/BG-SSIM/BG-LPIPS(alex)
├── perf_aggregator.py        # [待实现] 读取 per_sample_perf.jsonl 汇总生成 perf_summary.json（含 L1 Mean/Median/P95、L2/L3 拆分、逐步骤均值曲线、按类别均值）
└── runner.py                 # [待实现] 评测总控：读取 experiments/<exp_id>/records.jsonl + Baseline records，输出 per_sample_metrics.jsonl 与 metrics.json（含 overall + by_category 分组）
```

---

## 三、 各 Benchmark 必测指标清单

### 1. Kontext-Bench（按 5 大类别分组汇报：`local` / `global` / `character_ref` / `style_ref` / `text_editing`）
- **效率指标**：`perf_summary.json`（端到端与去噪加速比、L1 4 阶段统计、子集 L2/L3 拆分与步间曲线、峰值显存、按 5 类分组均值）
- **相对 Baseline 近似保真度（Accel vs. Baseline，原生分辨率）**：
  - `PSNR ↑`、`SSIM ↑`、`LPIPS (alex) ↓`、`CLIP-I (ViT-L/14) ↑`、`DINOv2 (ViT-B/14) ↑`

### 2. PIE-Bench++（按 3 大编辑类别分组汇报：`object_level` / `attribute_level` / `image_level`）
- **效率指标**：同上，按 3 大类别分组均值
- **相对 Baseline 近似保真度（Accel vs. Baseline，原生 1024×1024 分辨率）**：
  - `PSNR ↑`、`SSIM ↑`、`LPIPS (alex) ↓`、`CLIP-I (ViT-L/14) ↑`、`DINOv2 (ViT-B/14) ↑`
- **文本遵循与多属性编辑指标（Baseline 与 Accel 各自测，参照 `arXiv:2406.00985v3`）**：
  - `CLIP-T ↑`（生成图 vs 目标 prompt $P_{\text{tgt}}$）
  - `D-CLIP ↑`（Directional CLIP：$\cos(E_I(I_{\text{edt}}) - E_I(I_{\text{src}}),\; E_T(P_{\text{tgt}}) - E_T(P_{\text{src}}))$）
  - `AspAcc-CLIP ↑`（逐属性对比 $P_{\text{tgt}}$ 与回退 prompt $\hat{P}_{\text{tgt}}^j$ 的成功率 $k_s / k$）
- **非编辑区背景保持度（`1 - mask` 区域，512×512 对齐，Baseline 与 Accel 各自测）**：
  - `BG-PSNR ↑`、`BG-SSIM ↑`、`BG-LPIPS (alex) ↓`

---

## 四、 `src/engine/` 配套测速增强待办

配合评测与性能分析，后续代码实现阶段需对公共引擎做以下轻量增强（不破坏现有 L1 接口）：
1. **`src/engine/profiler.py`**：
   - `StageProfiler` 新增 `denoise_breakdown_timing` 与 `step_level_timing` 控制开关；
   - 新增 `stage(name, category="top" | "denoise_breakdown")` 与 `step(step_idx)` 上下文管理器；
   - `finalize()` 分别返回 `(timings_ms, denoise_breakdown_ms, step_timings_ms, peak_vram_gb)`。
2. **`src/methods/base.py`**：
   - `DenoiseContext` 新增 `profiler: StageProfiler | None = None`。
3. **`src/engine/kontext_runner.py`**：
   - `InferenceResult` 新增 `denoise_breakdown_ms: dict[str, float]` 与 `step_timings_ms: list[float]`；
   - 在 `generate()` Stage 3、`default_denoise_loop()`、`default_denoise_step()` 中挂载 L2/L3 计时点（仅在对应开关打开时记录，全量测速默认关闭零开销）。
4. **`configs/baseline.yaml`**：
   - 在 `benchmark` 下补充 `denoise_breakdown_timing: false`、`step_level_timing: false`，并将实验根目录默认指向 `experiments`。
