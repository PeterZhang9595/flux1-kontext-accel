# Benchmarks 与三级数据划分规划 (`benchmarks/TODO.md`)

> 当前状态：**方案已对齐，待代码实现**。本目录负责 **Kontext-Bench** 与 **PIE-Bench++** 的离线下载、格式标准化、三级固定划分（`smoketest` / `subset` / `full`）及高速数据加载器。

---

## 一、 目标目录结构

```text
benchmarks/
├── TODO.md                         # 本规划说明（实现完成后更新为 README.md）
├── download_kontext_bench.py       # [待实现] 下载 Kontext-Bench、标准化 manifest_full.jsonl 并生成 subset/smoketest
├── download_pie_bench_pp.py        # [待实现] 下载 PIE-Bench++、离线解包图像与 mask、生成指令/回退 prompt 及三级 manifest
├── build_splits.py                 # [待实现] 固定随机种子的分层均衡抽样器（统一产出 subset 100 条与 smoketest 10 条）
├── dataset.py                      # [待实现] 内存级 manifest 读取、源图内存缓存复用与后台异步 PNG 落盘器 (AsyncImageSaver)
└── data/                           # 实际数据存放根目录（已被 .gitignore 忽略大文件，支持软链至大容量高速盘）
    ├── kontext_bench/
    │   ├── images/                 # 108 张源图
    │   ├── manifest_full.jsonl     # 全量 1,026 条
    │   ├── manifest_subset.jsonl   # 类别均衡子集 100 条
    │   └── manifest_smoketest.jsonl# 快速冒烟集 10 条
    └── pie_bench_pp/
        ├── images/                 # 700 张 512×512 源图
        ├── manifest_full.jsonl     # 全量 700 条（含 RLE mask、P_src、P_tgt、reverted_prompts）
        ├── manifest_subset.jsonl   # 类别均衡子集 100 条
        └── manifest_smoketest.jsonl# 快速冒烟集 10 条
```

---

## 二、 三级数据划分规范（双数据集统一）

为了兼顾「快速联调」、「日常消融 + 细粒度剖析」与「最终全量打榜」，**每个数据集均离线固化 3 份 `manifest_*.jsonl`**（锁定固定抽样种子如 `split_seed = 42`，全员共用同一批样本 ID）：

| 档位 (`split`) | `kontext_bench` 样本数 | `pie_bench_pp` 样本数 | 抽样与构成规则 | 对应测速档位 |
| :--- | :---: | :---: | :--- | :--- |
| **`smoketest`** | **10** | **10** | 从各任务大类中均匀选取，覆盖横/竖/方图与典型编辑类型，用于快速验证代码与评测管线跑通 | L1 + L2 + L3 |
| **`subset`** | **100** | **100** | **按任务类别分层均衡抽样**：<br>- Kontext-Bench：在 5 大类（`local` / `global` / `character_ref` / `style_ref` / `text_editing`）间保持相对均衡（如每类约 20 条，样本不足时按比例微调）<br>- PIE-Bench++：在 3 大编辑类别（`object_level` / `attribute_level` / `image_level`）间保持相对均衡（约 33 / 34 / 33 条），并兼顾单/双/多属性分布 | L1 + L2 + L3（含去噪步内拆分与逐步骤曲线） |
| **`full`** | **1,026** | **700** | 官方完整测试集，用于最终正式对比与报告主表 | **仅开 L1**（纯净端到端与 4 阶段测速） |

---

## 三、 统一 `manifest_*.jsonl` 字段契约

所有路径解析、Parquet 图像解包、类别映射以及 `PIE-Bench++` 的编辑指令与回退 prompt 构造，全部在 `download_*.py` 阶段**离线一次性完成**。

### 1. Kontext-Bench 样本格式
```json
{
  "sample_id": "kb_0000_00",
  "dataset": "kontext_bench",
  "image_path": "images/0000.jpg",
  "instruction": "make the cat very fat",
  "category": "local",
  "width": 1024,
  "height": 1024
}
```
- `category` 严格枚举为 5 类：`local`、`global`、`character_ref`、`style_ref`、`text_editing`。

### 2. PIE-Bench++ 样本格式
```json
{
  "sample_id": "pie_0000",
  "dataset": "pie_bench_pp",
  "image_path": "images/0000.png",
  "instruction": "Change the dog's color to white and add a red hat",
  "original_prompt": "a brown dog sitting on the grass",
  "editing_prompt": "a white dog wearing a red hat sitting on the grass",
  "reverted_prompts": [
    "a brown dog wearing a red hat sitting on the grass",
    "a white dog sitting on the grass"
  ],
  "num_aspects": 2,
  "category": "attribute_level",
  "editing_type": "change_color",
  "mask_rle": { "size": [512, 512], "counts": "..." },
  "width": 512,
  "height": 512
}
```
- `category` 严格归并为 **3 大编辑类别**：
  - `object_level`（对象级：`add_object`、`delete_object`、`change_object`）
  - `attribute_level`（属性级：`change_content`、`change_pose`、`change_color`、`change_material`）
  - `image_level`（整图/场景级：`change_background`、`change_style`）
- `reverted_prompts`：离线预先按 `arXiv:2406.00985v3` 规则构造好的 $k$ 条单属性回退 prompt（$\hat{P}_{\text{tgt}}^1, \dots, \hat{P}_{\text{tgt}}^k$），供离线评测直接计算 `AspAcc-CLIP`，避免评测时重复做文本解析。

---

## 四、 零 I/O 瓶颈数据层设计

1. **一次性加载 `manifest` 到内存**：批量推理启动时将目标 `manifest_*.jsonl` 一次性读入列表并解析绝对路径，推理循环中**零 `glob`、零 Parquet/JSON 反复读取**。
2. **源图内存缓存复用（`source_image_mem_cache: true`）**：针对 `Kontext-Bench` 1,026 条指令共享 108 张源图的特性，将解码后的 RGB `PIL.Image` 缓存于内存字典（仅占数十 MB），消除重复读盘与 JPEG 解码。
3. **后台异步 PNG 落盘（`AsyncImageSaver`）**：通过 `ThreadPoolExecutor(max_workers=io_workers)` 在后台线程完成原尺寸 PNG（及 PIE-Bench++ 的 `512×512` 双三次下采样副本）写盘，彻底移出 GPU 测速关键路径。
