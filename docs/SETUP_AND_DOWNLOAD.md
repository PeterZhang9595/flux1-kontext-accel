# 环境配置、模型与数据集下载及端到端运行指南 (`docs/SETUP_AND_DOWNLOAD.md`)

本文档面向**人类开发者与 AI Coding Agent**，提供在全新或已有环境（如远程 `Ubuntu 22.04 + NVIDIA RTX 4090 48GB` 主机）上，从零完成 **Python 依赖安装 → HF 镜像下载模型权重 → Benchmark 数据准备 → 环境变量路径对接 → 冒烟推理与离线评测验收** 的完整可执行流程。

> **核心原则**：所有本地模型路径均通过**环境变量**注入，**严禁**为适配本机路径而直接修改 `configs/baseline.yaml`。

---

## 一、 环境检查与依赖安装

### 1. 检查远程主机硬件与现有 Python / PyTorch 环境
在仓库根目录执行：

```bash
nvidia-smi
python --version
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'avail:', torch.cuda.is_available())"
```

- **若远程主机已预装匹配 CUDA 的 `torch >= 2.4.0`**：直接跳到第 2 步安装 `requirements.txt` 即可（不会覆盖现有 CUDA 版 PyTorch）。
- **若是空白环境（未装 PyTorch）**：先按主机 CUDA 版本安装 PyTorch 与 TorchVision（以 CUDA 12.4 为例）：
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  ```

### 2. 安装仓库全部依赖

```bash
pip install -r requirements.txt
# 若国内主机下载慢，可加清华镜像源：
# pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 一键依赖自检（确认关键库全部可用）

```bash
python -c "
import torch, torchvision, diffusers, transformers, accelerate, safetensors, sentencepiece, yaml, PIL, numpy, pyarrow, skimage, lpips, huggingface_hub
from diffusers import FluxKontextPipeline
print('ALL IMPORTS OK | torch:', torch.__version__, '| diffusers:', diffusers.__version__, '| cuda:', torch.cuda.is_available())
"
```

---

## 二、 模型权重下载（主模型 + CLIP + DINOv2 + LPIPS）

本仓库共依赖 **4 组权重**，全部支持离线本地路径加载：

| 用途 | 官方 Repo ID / 权重 | 代码加载位置 | 覆盖环境变量 |
| :--- | :--- | :--- | :--- |
| **12B 主生成模型** | `black-forest-labs/FLUX.1-Kontext-dev`（Gated） | `src/engine/builder.py` | `FLUX_KONTEXT_MODEL_PATH` |
| **CLIP 评测骨干** | `openai/clip-vit-large-patch14` | `src/eval/backbones.py` | `CLIP_MODEL_PATH` |
| **DINOv2 评测骨干** | `facebook/dinov2-base` | `src/eval/backbones.py` | `DINOV2_MODEL_PATH` |
| **LPIPS 评测骨干** | `lpips.LPIPS(net="alex")`（AlexNet） | `src/eval/backbones.py` | `TORCH_HOME`（可选） |

### 1. Gated 模型 Token 准备（仅 `FLUX.1-Kontext-dev` 需要）
1. 在浏览器登录 Hugging Face，打开 `https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev` 并点击同意使用协议（Accept License）。
2. 在 Hugging Face `Settings -> Access Tokens` 中创建一个 `Read` 权限的 Token（形如 `hf_xxxxxxxx`）。

### 2. 一键从 Hugging Face 镜像站下载（`scripts/download_models.py`）
脚本默认使用 **`https://hf-mirror.com`**，支持多线程断点续传，并默认跳过冗余的 BFL 单文件权重（`flux1-kontext-dev.safetensors` / `ae.safetensors`，节省约 24GB 空间）及非 PyTorch 的 TF/Flax 权重。

```bash
# 方式 A：下载到仓库默认 weights/ 目录（已被 .gitignore 忽略，不会误提交）
export HF_TOKEN="hf_xxxxxxxx"
python scripts/download_models.py

# 方式 B：下载到远程主机大容量数据盘目录（推荐在云服务器上使用）
python scripts/download_models.py --out-dir /data/models --token "hf_xxxxxxxx"

# 方式 C：仅下载免 Token 的评测模型（CLIP + DINOv2）
python scripts/download_models.py --models clip dinov2 --out-dir /data/models

# 可选：自定义镜像地址或开启 hf-transfer 加速
# pip install hf-transfer
# HF_HUB_ENABLE_HF_TRANSFER=1 python scripts/download_models.py --hf-endpoint https://hf-mirror.com --out-dir /data/models
```

### 3. （可选）提前缓存 LPIPS AlexNet 权重
如果远程主机在评测时完全断网，提前在有网时执行一次即可缓存到 `~/.cache/torch/hub/checkpoints/`（或 `$TORCH_HOME`）：

```bash
python -c "import lpips; lpips.LPIPS(net='alex'); print('LPIPS alex cached OK')"
```

### 4. 检查模型目录结构是否完整
下载完成后，目标目录（以 `weights/` 为例）应包含以下结构：

```text
weights/
├── env.sh                        # 脚本自动生成的环境变量导入文件
├── FLUX.1-Kontext-dev/
│   ├── model_index.json
│   ├── scheduler/
│   ├── text_encoder/
│   ├── text_encoder_2/
│   ├── tokenizer/
│   ├── tokenizer_2/
│   ├── transformer/
│   └── vae/
├── clip-vit-large-patch14/
│   ├── config.json
│   └── model.safetensors (或 pytorch_model.bin)
└── dinov2-base/
    ├── config.json
    └── model.safetensors (或 pytorch_model.bin)
```

---

## 三、 Benchmark 数据集下载与准备

仓库通过 Git 已锁定双数据集的三级 `manifest_*.jsonl`（`full` / `subset` / `smoketest`），原始图片因体积被 `.gitignore` 忽略。在远程主机上运行以下命令即可自动从 **`https://hf-mirror.com`** 拉取全部源图并校验 manifest：

```bash
# 1. 下载 Kontext-Bench（108 张源图 + 1,026 条任务，自动生成 full/subset/smoketest）
python -m benchmarks.download_kontext_bench

# 2. 下载 PIE-Bench++（700 张 512x512 源图 + RLE Mask + 回退 prompt，自动生成 full/subset/smoketest）
python -m benchmarks.download_pie_bench_pp
```

- **若已有本地数据集或需要存放在大容量磁盘**：
  - 支持离线目录导入：`--local-dir /path/to/local_dataset`
  - 支持指定数据盘：`--data-root /data/benchmarks`（或者直接软链：`ln -s /data/benchmarks benchmarks/data`）

### 数据集一键自检

```bash
python -c "
from benchmarks.dataset import load_manifest
for ds in ('kontext_bench', 'pie_bench_pp'):
    for sp in ('full', 'subset', 'smoketest'):
        rows = load_manifest(ds, sp)
        missing = sum(1 for r in rows if not r.abs_image_path.exists())
        print(f'{ds}/{sp}: {len(rows)} samples, missing_images={missing}')
"
```
正常输出应满足：`kontext_bench` 为 `1026 / 100 / 10`，`pie_bench_pp` 为 `700 / 100 / 10`，且所有 `missing_images=0`。

---

## 四、 路径对接：如何让推理与评测代码加载本地权重

代码中本地路径覆盖的优先级如下：
1. **推理引擎**（`src/engine/builder.py`）：
   - 优先读取环境变量 `FLUX_KONTEXT_MODEL_PATH`；
   - 未设置时才回退到 `configs/baseline.yaml` 中的 `black-forest-labs/FLUX.1-Kontext-dev`。
2. **离线评测**（`src/eval/backbones.py`）：
   - 优先读取 `CLIP_MODEL_PATH` 与 `DINOV2_MODEL_PATH`；
   - 未设置时才回退到 `openai/clip-vit-large-patch14` 与 `facebook/dinov2-base`。

### 推荐对接方式：直接 `source` 自动生成的 `env.sh`

```bash
# 若下载到了默认 weights/ 目录：
source weights/env.sh

# 若下载到了 /data/models 目录：
source /data/models/env.sh
```

`env.sh` 内部内容示例：
```bash
export HF_ENDPOINT="https://hf-mirror.com"
export FLUX_KONTEXT_MODEL_PATH="/data/models/FLUX.1-Kontext-dev"
export CLIP_MODEL_PATH="/data/models/clip-vit-large-patch14"
export DINOV2_MODEL_PATH="/data/models/dinov2-base"
```

- **如需每次登录远程终端自动生效**：把 `source /data/models/env.sh` 追加到 `~/.bashrc` 末尾。
- **若在纯离线/无外网环境运行**：额外加上：
  ```bash
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  ```
- **确认环境变量已生效**：
  ```bash
  echo "FLUX=$FLUX_KONTEXT_MODEL_PATH"
  echo "CLIP=$CLIP_MODEL_PATH"
  echo "DINO=$DINOV2_MODEL_PATH"
  ls -la "$FLUX_KONTEXT_MODEL_PATH/model_index.json" "$CLIP_MODEL_PATH/config.json" "$DINOV2_MODEL_PATH/config.json"
  ```

---

## 五、 端到端全流程运行与验收（Smoketest）

完成以上四步后，**务必在仓库根目录**按顺序执行冒烟验证（双数据集各 10 条，自动开启 L1+L2+L3）：

```bash
# 1. 确保已导入模型路径
source weights/env.sh

# 2. 跑 Baseline 冒烟推理（Kontext-Bench 10 条 + PIE-Bench++ 10 条）
python scripts/run_smoketest_infer.py --config configs/baseline.yaml --tag 50steps --dataset all

# 3. 跑 Baseline 冒烟离线评测（自动匹配最新 baseline 实验）
python scripts/run_smoketest_eval.py --method baseline --dataset all

# 4. 跑个人方法冒烟推理与评测（以 zyy 为例，自动对齐同 split 的 Baseline 计算 PSNR/SSIM/LPIPS/CLIP-I/DINOv2）
python scripts/run_smoketest_infer.py --config configs/methods/zyy.yaml --tag dev_v1 --dataset all
python scripts/run_smoketest_eval.py --method zyy --dataset all

# 5. 生成对比汇总表（Markdown + CSV）
python scripts/summarize_results.py --dataset kontext_bench --split smoketest --out experiments/summary_kontext_smoke
python scripts/summarize_results.py --dataset pie_bench_pp --split smoketest --out experiments/summary_pie_smoke
```

### 验收成功标准
每次推理 + 评测完成后，在 `experiments/<YYYYMMDD_HHMMSS>__<method>__<tag>__<dataset>__<split>/` 下应完整产出：
- `config_resolved.yaml`（完整生效配置快照）
- `exp_meta.json`（含 `git_commit`、GPU 硬件信息、起止时间、`baseline_exp_id`）
- `records.jsonl`、`per_sample_perf.jsonl`、`perf_summary.json`
- `per_sample_metrics.jsonl`、`metrics.json`（含 `overall` 与 `by_category`）
- `images/`（原生分辨率 PNG），以及 PIE-Bench++ 额外的 `images_512/`

---

## 六、 常见报错速查表（Troubleshooting）

| 报错现象 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| `401 Unauthorized` / `403 Forbidden`（下载 FLUX 时） | `FLUX.1-Kontext-dev` 为 Gated 仓库，未同意协议或未传 `HF_TOKEN` | 先在 HF 网页端同意协议，再设置 `export HF_TOKEN="hf_..."` 或传 `--token` 重试。 |
| `ImportError: cannot import name 'FluxKontextPipeline'` | `diffusers` 版本过低（早于 0.34.0） | 升级：`pip install -U "diffusers>=0.34.0"`。 |
| `ValueError: Cannot instantiate T5Tokenizer` / 缺 `sentencepiece` | 缺少 T5 分词器依赖 | 执行 `pip install sentencepiece protobuf`。 |
| 下载模型时仍直连 `huggingface.co` 超时 | 在 Python 导入 `huggingface_hub` 后才设置 `HF_ENDPOINT` | 在运行命令前先在 shell 中执行 `export HF_ENDPOINT=https://hf-mirror.com`，或直接使用 `scripts/download_models.py`。 |
| 推理时又去联网下载模型而不是读本地目录 | 终端未 `source weights/env.sh` 或环境变量名拼错 | 检查 `echo $FLUX_KONTEXT_MODEL_PATH`，确认路径指向包含 `model_index.json` 的目录。 |
| 离线评测时 `lpips` 卡在下载 AlexNet | 未提前缓存 torchvision AlexNet 权重 | 在有网环境执行 `python -c "import lpips; lpips.LPIPS(net='alex')"`，或把 `~/.cache/torch/hub/checkpoints/alexnet-*.pth` 拷贝至远程主机相同路径。 |
