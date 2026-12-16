# SLH · SeaPoST 跨区间调度

面向 FLUX.1-Kontext-dev 和确定性 FlowMatch Euler。默认 `idea4`，前 7 步和末步全算，50 步中共 16 次刷新。方法只改变刷新位置。推理端沿用 SeaPoST 的残差复用、速度线性修正和 FP32 Euler 重积分。

| variant | 调度 | 平滑 |
|---|---|---|
| idea4 | 二阶 DP，默认 stale_lambda=1.0 | SeaPoST |
| idea2 | 相同代价表，固定 stale_lambda=0 | SeaPoST |
| seapost_base | 历史全图 PVR 核与逆步长权重 | SeaPoST |
| seacache | 在线 SEA 阈值 | 无 |

## 固定锚点的投影实验

用 `fixed_post` 固定到历史 PVR 的 16 个锚点。以下命令独立运行，无需加载标定文件。每张图共用一次 50 步参考和一次 16 步 Base，每个列出的候选再跑 16 次完整前向。

```bash
HF_HUB_OFFLINE=1 python -m src.methods.slh.probe_projection --sample-ids kb_0073_03 kb_0084_00 --compare v3 linear future
```

- `linear` 直接用两端速度对 σ 线性插值，重新积分跳过的步。
- `v3` 把插值终点与 PoST 终点之差投影到本段 PoST 修正方向，立即调整。
- `v2` 将相同调整延迟到下一次刷新，作为可选消融。
- `future` 到下一次刷新 c 时，额外用左锚点 a 的残差计算一次轻量预测。以 a 的缓存为共同参照，取 b、c 两处预测误差。假定误差在修正方向上随步号二次变化，积分其相对线性 PoST 的差值，仅更新上一段修正方向上的分量。该假设无法保证消除非线性自然演化。不会重跑已完成的区间。

`--max-delta` 默认 0.5，限制相对于原 PoST 修正量的额外调整比例，纯插值不受限。JSON 中的 `alpha` 是截断前估计，`delta` 是实际使用的增量系数。`final_latent_reduction` 为 1 减去候选与 Base 的平均最终 latent MSE 之比，两者均相对同图同种子的 50 步轨迹。正数代表该误差下降。正式图片评测可用已有推理脚本，附加 `--set method.params.variant=fixed_post --set method.params.projection_mode=future` 并使用独立 tag。Base 对应 `disabled`。

## 标定和检查

在仓库根目录运行。沿用团队模型路径和数据目录。只需标定一次，两种 DP 共用结果。

```bash
python -m src.methods.slh.calibrate --dataset kontext_bench --num-samples 10
python -m src.methods.slh.calibrate --preview --stale-lambda 1.0
```

默认写入 `src/methods/slh/profiles/kontext_idea4.json`。旧 `kontext_pvr.json` 缺少区间数据，只能用于 PVR 对照。新文件也含全图核，在没有旧文件或需要同一批标定图时，给 seapost_base 指定 `--set method.params.profile_path=src/methods/slh/profiles/kontext_idea4.json`。请记录具体使用哪份核。

标定会打印两组从 1 开始的锚点、修正后误差和未乘 λ 的跨区间代价。如果两组列表相同，只需跑一组。调整 λ 或预算可以单独使用 `--preview`，无需加载模型。预览参数不会写回 YAML，推理请用相同的 `--set method.params.stale_lambda=...` 和 `--set method.params.budget_steps=...`。

## 实验

```bash
set -e
BASE=experiments/20261207_011912__baseline__50steps__kontext_bench__smoketest
for variant in idea2 idea4; do
  python scripts/run_smoketest_infer.py --config configs/methods/slh.yaml --dataset kontext_bench --tag "${variant}_v4" --set method.params.variant="$variant"
  python scripts/run_smoketest_eval.py --method slh --dataset kontext_bench --tag "${variant}_v4" --baseline-dir "$BASE"
done
python scripts/summarize_results.py --dataset kontext_bench --split smoketest
```

核对每张图的 `refresh_steps`、`smoothed_steps` 和 `stale_lambda`。先比较同一批样本的 LPIPS、PSNR、SSIM 和实际耗时，再看分类别变化。不要只用标定目标挑选最佳结果。

## 备份与测试

旧 Plan A、B、AB 及其配置、说明和标定脚本都保存在提交 `b38f64f`（本地备份分支 `backup/slh-pre-idea4-b38f64f`）。如需复现实验，可用 `git worktree add --detach ../slh-v3 b38f64f` 单独检出。未跟踪的权重、标定文件和日志需要复用原路径。更早的 `backup_uniform/` 未改动。

`python -m unittest src.methods.slh.test_idea4 -v` 可用 CPU 测试 DP、标定和连续采样。详见 [PLAN.md](PLAN.md)。

## 纯 SeaCache 误差探针

从仓库根目录执行 `HF_HUB_OFFLINE=1 python -m src.methods.slh.probe_sea`。默认按类别轮选 5 张不同源图，排除 smoketest 和 subset 的源图。每步执行一次完整模型，保存误差标签。此处不使用 PVR、回放或任何离线核。

- 默认 `--trajectory teacher` 按完整速度推进。可用 `--trajectory cache` 复验真实缓存轨迹，跳过步的完整前向仅提供标签。这两种模式都不是测速或画质评测。
- 模拟刷新决策与原版 SEA 相同，按全图累计距离和 YAML 中的阈值刷新，首末步强制刷新。可通过 `--threshold` 覆盖。统计中报告平均刷新数，不保证 16 步。
- 在刷新步用当前预测干净 latent 与参考 latent 的余弦失配度生成软权重，0.08 到 0.45 线性映射到 [0,1]。掩码冻结至下一刷新步评分结束。如果某侧权重占比低于 5%，仅统计全图。
- 每步记录区域累计 SEA 相对 L1 距离 D、同状态下缓存速度与完整速度的相对 L1 误差 E。刷新时先预测，再用 E/D 更新 EMA。模拟跳过步和强制末步的误差不进入更新。每张图重新初始化，无跨图拟合。
- JSON 写到 outputs/。可运行 `python -m src.methods.slh.probe_sea --rescore outputs/实际文件名.json --ema 0.25` 在原轨迹上重算，不加载模型，不改变刷新位置。

汇总只评分第一次有效更新后原调度会跳过的步。`full.mae` 比较首次观测固定系数 frozen 与在线更新 global_ema。`edit.mae` 和 `bg.mae` 在同一目标上比较全图预测 global_ema、区域距离乘全图系数 shared、区域距离乘独立系数 regional。区域系数尚未初始化时回退 shared。检查 regional_ready_skips，避免在有效样本极少时下结论。

`ema_mae_reduction` 为 1 减去新旧 MAE 比值，全图比较 global_ema 与 frozen，分区比较 regional 与 shared。正数表示预测误差减少。`images_improved` 按图片分别比较，汇总 MAE 按有效步汇集。距离与误差的秩相关以及相邻刷新系数的秩相关均按图计算后取均值。常量序列或不足三对时不计算秩相关。决定是否继续时也要看各图结果与跳过步样本数。

### 用已有日志比较区域校准策略

在仓库根目录运行 `python src/methods/slh/compare_sea.py`。默认读取 outputs 下按文件名时间戳最新的五图缓存探针日志，检查首行显示的输入路径。也可显式传入原始 JSON 文件路径，支持 teacher 轨迹。可加 `--out outputs/sea_compare.json` 保存各图 MAE，已存在的文件不会被覆盖。

沿用原日志的刷新决策、区域图和两套系数预测。shared 和 regional 是原始对照。asymmetric 对编辑区取 regional、对背景取 shared。half 是等权平均。shrink 按此前刷新点的绝对预测误差 EMA 分配权重，独立预测的权重为 L_shared / (L_shared + L_regional)，无历史或两者都为零时用 0.5。select 采用历史误差较小的一方，平局用 shared。每张图独立，失去有效分区时清空历史。默认最新损失权重为 0.5，可用 `--loss-ema` 调整。

只在原调度的跳过步评分。vs 列为相对 MAE 降幅，正数为改善。W/L 按图片统计相对 asymmetric 的胜负，平局不计。该实验只比较风险预测，不能推断改变刷新位置后的画质。
