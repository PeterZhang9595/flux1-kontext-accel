# 画质与图像编辑评测指标规范 (`docs/EVAL_METRICS.md`)

本文档定义 `flux1-kontext-accel` 项目在 **Kontext-Bench** 与 **PIE-Bench++** 两个基准上的全部离线画质与编辑质量评测指标、模型骨干锁定、数学定义、分辨率对齐约定及分组汇报规范。

---

## 一、 核心设计原则与模型骨干锁定

1. **推理与评测进程完全解耦**：
   - 推理脚本只负责生成图片与落盘性能日志至 `experiments/<exp_id>/`。
   - 评测脚本作为独立进程读取 `experiments/<exp_id>/records.jsonl`（以及对应 Baseline 实验的 `records.jsonl`），不与 12B 模型共享显存，支持随时复测或增补指标。
2. **评测模型骨干全队统一锁定**（严禁私自更换版本，确保不同实验结果可横向对比）：

| 评测组件 | 锁定模型 / 配置 | 备注 |
| :--- | :--- | :--- |
| **CLIP** | `openai/clip-vit-large-patch14`（`CLIP ViT-L/14`） | 全套 `CLIP-I`、`CLIP-T`、`D-CLIP`、`AspAcc-CLIP` 统一共用同一权重 |
| **DINO** | `facebook/dinov2-base`（`DINOv2 ViT-B/14`） | 提取 `[CLS]` token L2 归一化特征计算余弦相似度 |
| **LPIPS** | `lpips.LPIPS(net="alex")` | 输入像素归一化至 `[-1, 1]`，与主流扩散加速文献口径对齐 |
| **PSNR / SSIM** | `skimage.metrics` / `torchmetrics`（`data_range=1.0`，RGB 通道） | 固定参数，统一 float32 计算 |

---

## 二、 分辨率对齐约定

- **Kontext-Bench**（原生输入多长宽比，引擎按 `match_input_bucket` 输出约 1MP 分辨率）：
  - `Accel vs. Baseline` 的全部 5 项指标均在**原生输出分辨率**下逐像素对齐计算（同一 `sample_id` 在 Baseline 与加速方法上输出尺寸严格一致）。
- **PIE-Bench++**（原始源图与 RLE `mask` 均为 `512×512`，而 `FLUX.1-Kontext-dev` 原生输出为 `1024×1024`）：
  - **`Accel vs. Baseline`（5 项近似保真度指标）**：在 **1024×1024 原生输出分辨率**下计算，避免下采样掩盖高频模糊或棋盘/块状伪影。
  - **`Edited vs. Source` 及非编辑区背景保持度（`1 - mask`）**：将生成图经 **Bicubic（双三次插值）下采样至 `512×512`**（对应 `images_512/`），与 `512×512` 源图及解码后的 `512×512` RLE mask 逐像素对齐后再计算。
  - **CLIP-T / D-CLIP / AspAcc-CLIP**：由 `CLIP ViT-L/14` 官方图像预处理器直接对生成图（与原图）做标准 resize/center-crop 编码。

---

## 三、 评测指标总览矩阵

| 指标组 | 指标名称 | 方向 | 对比对象 | Kontext-Bench | PIE-Bench++ |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **A. 相对 Baseline 近似保真度** | `PSNR` | ↑ | `I_accel` vs `I_baseline`（原生分辨率） | ✅ | ✅ |
| | `SSIM` | ↑ | `I_accel` vs `I_baseline`（原生分辨率） | ✅ | ✅ |
| | `LPIPS (alex)` | ↓ | `I_accel` vs `I_baseline`（原生分辨率） | ✅ | ✅ |
| | `CLIP-I` (`ViT-L/14`) | ↑ | `I_accel` vs `I_baseline` | ✅ | ✅ |
| | `DINOv2` (`ViT-B/14`) | ↑ | `I_accel` vs `I_baseline` | ✅ | ✅ |
| **B. 文本遵循与方向编辑** | `CLIP-T` (`ViT-L/14`) | ↑ | `I_edt` vs $P_{tgt}$（Baseline & Accel 各自测） | — | ✅ |
| | `D-CLIP` (`ViT-L/14`) | ↑ | $(I_{edt}, I_{src})$ vs $(P_{tgt}, P_{src})$（Baseline & Accel 各自测） | — | ✅ |
| | `AspAcc-CLIP` (`ViT-L/14`) | ↑ | $I_{edt}$ vs $P_{tgt}$ 及各属性回退 prompt $\hat{P}_{tgt}^j$（Baseline & Accel 各自测） | — | ✅ |
| **C. 非编辑区背景保持度** | `BG-PSNR`（`1 - mask`） | ↑ | `I_edt (512)` vs `I_src (512)`（Baseline & Accel 各自测） | — | ✅ |
| | `BG-SSIM`（`1 - mask`） | ↑ | `I_edt (512)` vs `I_src (512)`（Baseline & Accel 各自测） | — | ✅ |
| | `BG-LPIPS (alex)`（`1 - mask`） | ↓ | `I_edt (512)` vs `I_src (512)`（Baseline & Accel 各自测） | — | ✅ |

> **说明**：当评测对象本身就是 `baseline` 实验时，跳过 A 组（或标记为 `null`），仅计算 PIE-Bench++ 上的 B 组与 C 组，作为各加速方法对比的基准线。

---

## 四、 各指标精确计算定义

### 1. A 组：相对 Baseline 近似保真度（双 Benchmark 必测）

由于两个 Benchmark 均无像素级 Ground-Truth 目标图，且全队统一锁定 `sample_idx` 对应的 CPU 随机种子，加速方法生成图 $I_{\text{accel}}$ 与 50 步 Baseline 生成图 $I_{\text{base}}$ 之间的差异直接刻画加速算法引入的近似误差：

- **PSNR ↑**：基于 $[0, 1]$ 浮点图像的峰值信噪比（单位 dB）。
- **SSIM ↑**：RGB 三通道结构相似性（窗口大小 11，`data_range=1.0`）。
- **LPIPS ↓**：`lpips.LPIPS(net="alex")`，输入张量归一化至 $[-1, 1]$。
- **CLIP-I ↑**：使用 `CLIP ViT-L/14` 图像编码器 $E_I$ 计算 L2 归一化特征的余弦相似度：
  $$\text{CLIP-I} = \cos\big(E_I(I_{\text{accel}}),\; E_I(I_{\text{base}})\big)$$
- **DINOv2 ↑**：使用 `DINOv2 ViT-B/14` 编码器 $E_D$ 提取 `[CLS]` 特征计算余弦相似度，衡量细粒度空间构图与结构一致性：
  $$\text{DINOv2} = \cos\big(E_D(I_{\text{accel}}),\; E_D(I_{\text{base}})\big)$$

### 2. B 组：PIE-Bench++ 文本遵循与多属性编辑指标（参照 ParallelEdits, `arXiv:2406.00985v3`）

记原图为 $I_{\text{src}}$，编辑后生成图为 $I_{\text{edt}}$，源图像描述为 $P_{\text{src}}$，目标图像描述为 $P_{\text{tgt}}$，$E_I$、$E_T$ 分别为 `CLIP ViT-L/14` 的图像与文本编码器（输出均经 L2 归一化）：

- **CLIP-T ↑**（图文相似度）：
  $$\text{CLIP-T} = \cos\big(E_I(I_{\text{edt}}),\; E_T(P_{\text{tgt}})\big)$$
  （习惯上可同时保留原始余弦值 $[0, 1]$ 或乘以 100 的百分制展示，代码内统一以原始余弦值存储、`summarize_results.py` 展示时标明单位。）
- **D-CLIP ↑**（Directional CLIP Similarity，方向语义对齐度）：
  $$\Delta I = E_I(I_{\text{edt}}) - E_I(I_{\text{src}}), \qquad \Delta T = E_T(P_{\text{tgt}}) - E_T(P_{\text{src}})$$
  $$\text{D-CLIP} = \cos(\Delta I,\; \Delta T) = \frac{\Delta I \cdot \Delta T}{\|\Delta I\|_2 \, \|\Delta T\|_2}$$
  衡量「图像变化方向」与「文本语义变化方向」是否一致。
- **AspAcc-CLIP ↑**（Aspect Accuracy-CLIP，多属性编辑准确率，严格参照 `arXiv:2406.00985v3`）：
  - 设样本目标 prompt $P_{\text{tgt}}$ 包含 $k$ 个被编辑的属性（aspects）$\{\mathcal{A}_{\text{edt}}^1, \dots, \mathcal{A}_{\text{edt}}^k\}$。
  - 对第 $j$ 个属性（$j = 1, \dots, k$），构造回退 prompt $\hat{P}_{\text{tgt}}^j$：**仅将 $P_{\text{tgt}}$ 中的第 $j$ 个目标属性 $\mathcal{A}_{\text{edt}}^j$ 替换回原属性 $\mathcal{A}_{\text{src}}^j$**，其余属性保持目标状态。
  - 计算两个 CLIP 相似度：
    $$s_1 = \cos\big(E_I(I_{\text{edt}}),\; E_T(P_{\text{tgt}})\big), \qquad s_2 = \cos\big(E_I(I_{\text{edt}}),\; E_T(\hat{P}_{\text{tgt}}^j)\big)$$
  - 若 $s_1 > s_2$，判定第 $j$ 个属性编辑成功（记 1 分，否则 0 分）。设该样本成功属性数为 $k_s$，则单样本 Aspect Accuracy 为：
    $$\text{AspAcc-CLIP} = \frac{k_s}{k}$$
  - 数据集级结果取所有样本均值（并在需要时可按单属性/双属性/多属性统计）。

### 3. C 组：PIE-Bench++ 非编辑区背景保持度（`1 - mask` 区域，512×512）

从 PIE-Bench++ 的 RLE 掩码解码得到二值编辑区掩码 $M \in \{0, 1\}^{512 \times 512}$（$M = 1$ 为编辑区，$M_{\text{bg}} = 1 - M$ 为非编辑背景区）：
- **BG-PSNR ↑**：仅在 $M_{\text{bg}} = 1$ 的像素集合上计算 MSE 再换算 PSNR（若整图编辑导致 $\sum M_{\text{bg}} = 0$ 则该样本跳过背景项并记录计数）。
- **BG-SSIM ↑**：将 $I_{\text{edt}}$ 与 $I_{\text{src}}$ 同乘背景掩码 $M_{\text{bg}}$（或取背景像素上的局部 SSIM map 均值，实现时采用 PIE-Bench 官方标准口径并在代码注释中写明）。
- **BG-LPIPS (alex) ↓**：将 $I_{\text{edt}} \odot M_{\text{bg}}$ 与 $I_{\text{src}} \odot M_{\text{bg}}$ 送入 `lpips.LPIPS(net="alex")` 计算（与 PIE-Bench 官方评测脚本一致）。

---

## 五、 双 Benchmark 分组汇报规范

两个数据集的 `metrics.json` 与 `perf_summary.json` **均必须同时输出「全局均值（`overall`）」与「按任务类别分组结果（`by_category`）」**：

### 1. Kontext-Bench：按 5 大官方任务类别分组（共 1,026 条）

| `category` 键名 | 含义 | 全量样本数 |
| :--- | :--- | :---: |
| `local` | Instruction Editing - Local（局部编辑） | 416 |
| `global` | Instruction Editing - Global（全局编辑） | 262 |
| `character_ref` | Character Reference（主体/人物一致性生成） | 193 |
| `style_ref` | Style Reference（风格参考生成） | 63 |
| `text_editing` | Text Editing（图像文字编辑） | 92 |

### 2. PIE-Bench++：按 3 大编辑类型分组（共 700 条）

PIE-Bench++ 原论文包含 9 种细粒度编辑类型，统一归并为以下 **3 大类**作为主分组键 `category`（同时在 `manifest` 中保留原始 9 类 `editing_type` 与属性数 `num_aspects`，支持后续按需下钻）：

| `category` 键名 | 含义 | 包含的原始 9 种细粒度编辑类型 |
| :--- | :--- | :--- |
| `object_level` | 对象级编辑 | `add_object`、`delete_object`、`change_object` |
| `attribute_level` | 属性级编辑 | `change_content`、`change_pose`、`change_color`、`change_material` |
| `image_level` | 整图/场景级编辑 | `change_background`、`change_style` |

---

## 六、 评测输出文件结构

离线评测脚本运行完毕后，在对应实验目录 `experiments/<exp_id>/` 下生成两份文件：
1. **`per_sample_metrics.jsonl`**：每张图一行，记录 `sample_id`、`category` 及该样本全部指标数值（方便快速筛选最差案例做定性拼图分析）。
2. **`metrics.json`**：汇总指标文件，包含 `exp_id`、`baseline_exp_id`、`dataset`、`split`、`num_samples`、`eval_models`（记录 CLIP/DINOv2/LPIPS 精确版本）、`overall`（全集均值）以及 `by_category`（按 5 类或 3 类分组的均值与样本数）。
