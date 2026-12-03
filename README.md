# FLUX.1 Kontext (12B) 图像编辑推理加速框架 (`flux1-kontext-accel`)

面向 `black-forest-labs/FLUX.1-Kontext-dev` (12B) 图像编辑生成模型的多人协作推理加速代码仓库。基于 `diffusers.FluxKontextPipeline` 构建，采用**透明四阶段引擎 + 零冲突动态 Adapter** 架构，支持小组成员在各自独立分支与专属目录中并行替换或优化 `Attention`、`Transformer`、`Scheduler/Step`、`Cache` 或完整 `Denoising Loop`。

---

## 一、 仓库目录结构

```text
flux1-kontext-accel/
├── configs/
│   ├── baseline.yaml                # 团队已锁定的统一 Baseline 配置（请勿私自修改）
│   ├── baseline_config_panel.html   # 离线可交互 Baseline 参数面板（浏览器双击打开）
│   └── methods/                     # 四位成员各自的增量 YAML 配置（继承 baseline.yaml）
│       ├── zyy.yaml
│       ├── lzx.yaml
│       ├── slh.yaml
│       └── ljw.yaml
├── docs/
│   ├── SETUP_AND_DOWNLOAD.md        # 新手/Agent 必读：环境配置、HF 镜像下载模型/数据集、路径对接与冒烟验收
│   ├── COLLABORATION.md             # 必读：多人 Git 分支开发、修改边界与合并指南
│   ├── DESIGN.md                    # 核心 Pipeline 引擎设计与 Adapter 交互契约说明
│   ├── PROFILING_AND_CONSTRAINTS.md # L1/L2/L3 三级测速规范、落盘格式与成员开发约束
│   ├── EVAL_METRICS.md              # Kontext-Bench 与 PIE-Bench++ 全部画质/编辑指标规范
│   └── EXPERIMENT_LOGGING.md        # 共享 4090 主机一页式实验记录流程与 `--tag` 命名规范
├── requirements.txt                 # Python 依赖清单（适配 RTX 4090 / Ubuntu 22.04）
├── src/
│   ├── config.py                    # 支持 _base_ 继承与点号覆盖的 YAML 加载器
│   ├── engine/                      # 核心推理底座（builder / kontext_runner / L1-L3 profiler）
│   ├── methods/                     # 动态适配器基类 + baseline 与四位成员独立算法包
│   │   ├── base.py
│   │   ├── baseline/
│   │   ├── zyy/
│   │   ├── lzx/
│   │   ├── slh/
│   │   └── ljw/
│   └── eval/                        # 离线画质评测与性能汇总模块（CLIP ViT-L/14, DINOv2, LPIPS-alex）
├── benchmarks/                      # Kontext-Bench & PIE-Bench++ 下载、三级均衡划分与异步 I/O 数据层
├── scripts/                         # 三级实验运行脚本（smoketest / subset / full）、汇总表与拼图工具
└── experiments/                     # 标准实验归档目录（每次实验独立子目录，已由 .gitignore 忽略大文件）
```

---

## 二、 已锁定的团队 Baseline 核心配置概览

> 完整配置见 [`configs/baseline.yaml`](configs/baseline.yaml)，也可直接在浏览器打开 [`configs/baseline_config_panel.html`](configs/baseline_config_panel.html) 可视化查看或导出个人配置。

- **硬件与系统标尺**：`NVIDIA GeForce RTX 4090 (48GB)` · `Ubuntu 22.04`
- **精度与驻留策略**：`torch_dtype=bfloat16` | `offload_mode=none`（全模型常驻 GPU，消除 PCIe 搬运干扰）
- **随机种子规则**：`seed=42`（CPU Generator，第 `i` 个样本固定使用 `seed + i`）
- **推理与分辨率参数**：`num_inference_steps=50` | `guidance_scale=2.5` | `true_cfg_scale=1.0` | `max_sequence_length=512` | `resolution_mode=match_input_bucket` (`max_area=1024²`, `auto_resize=true`)
- **调度与算子基线**：`FlowMatchEulerDiscreteScheduler`（动态指数偏移 `[0.5, 1.15]`） | `attention.backend=native` | 无 QKV 融合 | 无 `torch.compile` | 无缓存 (`cache=none`)

---

## 三、 快速开始（成员算法开发与单图验证）

1. **先阅读协作规范**：开发前请先看 [`docs/COLLABORATION.md`](docs/COLLABORATION.md) 与 [`docs/DESIGN.md`](docs/DESIGN.md)，切出个人分支后再在专属方法目录与配置中开发。
2. **重命名占位目录为实际方法名**：当前 `src/methods/<缩写>/` 与 `configs/methods/<缩写>.yaml`（`zyy` / `lzx` / `slh` / `ljw`）仅为成员占位模板。开始实现具体算法时，请将**自己的占位文件夹与配置文件改名为对应的方法名**（仅限小写字母、数字和下划线 `_`，勿用 `-`，例如 `teacache`、`spotedit`），并同步更新：
   - `src/methods/<缩写>/` → `src/methods/<method_name>/`（同步修改 `adapter.py` 中的 `from src.methods.<method_name>.core import ...` 与 `Adapter.name`）
   - `configs/methods/<缩写>.yaml` → `configs/methods/<method_name>.yaml`（同步修改其中的 `method.name` 与 `experiment_name`）
3. **本地权重路径覆盖（可选）**：在远程 Ubuntu 主机上若已将模型下载至本地目录，无需修改 YAML，直接设置环境变量即可：
   ```bash
   export FLUX_KONTEXT_MODEL_PATH="/path/to/local/FLUX.1-Kontext-dev"
   ```
4. **Python 最小调用示例**：
   ```python
   from src.engine import KontextEngine

   # 加载 Baseline 或个人配置（如 "configs/methods/zyy.yaml"）
   engine = KontextEngine.from_config("configs/baseline.yaml")
   engine.warmup(num_runs=2)

   result = engine.generate(
       image="input.jpg",
       prompt="Turn the daytime street into a cyberpunk neon night scene",
       sample_idx=0,
   )
   result.image.save("outputs/result.png")
   print("Timings (ms):", result.timings_ms)
   print("Peak VRAM (GB):", f"{result.peak_vram_gb:.2f}")
   ```

---

## 四、 Benchmark 准备、三级批量推理与离线评测

1. **离线下载并生成三级 `manifest`（`full` / `subset 100` / `smoketest 10`）**：
   ```bash
   python -m benchmarks.download_kontext_bench
   python -m benchmarks.download_pie_bench_pp
   ```

2. **三档推理与离线评测（结果自动归档至 `experiments/<exp_id>/`）**：
   ```bash
   # 1) 冒烟验证（双数据集各 10 条，开启 L1+L2+L3）
   python scripts/run_smoketest_infer.py --config configs/baseline.yaml --tag 50steps
   python scripts/run_smoketest_eval.py  --method baseline --dataset all

   # 2) 类别均衡子集消融（双数据集各 100 条，自动开启 L1+L2+L3 细粒度耗时拆分与步间曲线）
   python scripts/run_subset_infer.py --config configs/methods/zyy.yaml --tag cache_v1 --dataset all
   python scripts/run_subset_eval.py  --method zyy --dataset all

   # 3) 全量正式基准（强制仅开 L1 纯净测速）
   python scripts/run_full_infer.py --config configs/methods/zyy.yaml --tag cache_v1 --dataset kontext_bench
   python scripts/run_full_eval.py  --method zyy --dataset kontext_bench
   ```

3. **汇总对比总表与定性对比拼图**：
   ```bash
   python scripts/summarize_results.py --dataset kontext_bench --split subset --out experiments/summary_kontext_subset
   python scripts/make_grid.py --exp-dirs experiments/<base_exp> experiments/<zyy_exp> --num-samples 5 --out experiments/grid_compare.png
   ```
