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
