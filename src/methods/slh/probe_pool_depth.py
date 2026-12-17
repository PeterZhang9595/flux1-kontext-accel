"""Paired FLUX-Kontext probe. Run from the repository root with
python -m src.methods.slh.probe_pool_depth --num-samples 1

Keep the 50-step teacher schedule even for a short prefix. Candidates see
the teacher state and previous teacher cache, and never advance the scheduler.
Errors are relative L2 on target tokens. Timings are isolated DiT forwards.
"""
from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import torch
import torch.nn.functional as F
from torch import nn

from src.config import load_config
from src.methods.base import BaseAdapter


@dataclass(frozen=True)
class Grid:
    h: int
    w: int

    def pool(self, x):
        spatial = x.unflatten(1, (self.h, self.w)).permute(0, 3, 1, 2)
        reduced = F.avg_pool2d(spatial, 2, 2, ceil_mode=True, count_include_pad=False)
        return reduced.permute(0, 2, 3, 1).flatten(1, 2)

    def up(self, x):
        # Repeat and trim, including the singleton edge of odd aspect-ratio buckets.
        small = x.unflatten(1, ((self.h + 1) // 2, (self.w + 1) // 2))
        return small.repeat_interleave(2, 1).repeat_interleave(2, 2)[:, :self.h, :self.w].flatten(1, 2)

    def low(self, x):
        return self.up(self.pool(x))


def rel(pred, truth):
    truth = truth.float()
    return (pred.float() - truth).norm() / truth.norm().clamp_min(1e-12)


def band_stats(grid, now, prev):
    # Block means and within-cell detail are complementary orthogonal projections.
    r, p = now.float(), prev.float()
    lo = grid.low(r)
    hi = r - lo
    prev_lo = grid.low(p)
    prev_hi = p - prev_lo
    delta = (r - p).square().sum()
    return dict(low_change=rel(prev_lo, lo), high_change=rel(prev_hi, hi),
                low_delta_share=(lo - prev_lo).square().sum() / delta.clamp_min(1e-20),
                reuse=rel(p, r), oracle_low_hf=rel(lo + prev_hi, r))


def joint(output):
    # Older Diffusers single blocks use one packed tensor, newer ones return (text, image).
    return torch.cat(output, 1) if isinstance(output, (tuple, list)) else output


def run_blocks(blocks, state, nt, separate, kwargs):
    if separate:
        text, image = state[:, :nt], state[:, nt:]
        for block in blocks:
            text, image = block(hidden_states=image, encoder_hidden_states=text, **kwargs)
        return torch.cat((text, image), 1)
    for block in blocks:
        state = block(hidden_states=state, **kwargs)
    return state


class Middle(nn.Module):
    """A = layers 20-31, B = 32-49. The native transformer handles both ends."""

    def __init__(self, blocks, grid, nt, rope, previous, mode):
        super().__init__()
        self.a, self.b = blocks[:12], blocks[12:30]
        self.grid, self.nt, self.rope = grid, nt, rope
        self.previous, self.mode = previous, mode

    def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
        separate = encoder_hidden_states is not None
        x = torch.cat((encoder_hidden_states, hidden_states), 1) if separate else hidden_states
        nt, grid = self.nt, self.grid
        n = grid.h * grid.w
        target = slice(nt, nt + n)
        a_old, b_old = self.previous
        if self.mode == "reuse_ab":
            y = x + a_old
        elif self.mode in ("reuse_b", "check"):
            y = run_blocks(self.a, x, nt, separate, kwargs)
        else:
            # Keep reference and text intact. Recompute RoPE on pooled cell centers.
            z = grid.pool(x[:, target])
            packed = torch.cat((x[:, :nt], z, x[:, nt + n:]), 1)
            small = run_blocks(self.a, packed, nt, separate,
                               dict(kwargs, image_rotary_emb=self.rope))
            end = nt + z.size(1)
            update = grid.up(small[:, nt:end] - z)
            if self.mode != "pool_skip":
                old = a_old[:, target]
                update = update + (old - grid.low(old))
            y = torch.cat((small[:, :nt], x[:, target] + update, small[:, end:]), 1)
        self.a_out = y[:, target]
        if self.mode in ("hf_only", "check"):
            out = run_blocks(self.b, y, nt, separate, kwargs)
        else:
            out = y + b_old
        return (out[:, :nt], out[:, nt:]) if separate else out


MODES = ("reuse_ab", "reuse_b", "pool_skip", "hf_skip", "hf_only")


class Probe(BaseAdapter):
    def __init__(self, cfg, steps, through):
        super().__init__(cfg)
        self.steps, self.through = steps, through

    def before_sample(self, pipe, sample_meta):
        super().before_sample(pipe, sample_meta)
        self.rows = []

    def denoise_loop(self, ctx):
        model = ctx.pipe.transformer
        blocks = model.single_transformer_blocks
        if len(model.transformer_blocks) != 19 or len(blocks) != 38:
            raise ValueError("Expected 19 double and 38 single FLUX blocks.")
        if ctx.do_true_cfg or ctx.joint_attention_kwargs or ctx.latents.size(0) != 1:
            raise ValueError("Use the default single-image, distilled-guidance baseline.")
        if self.through > len(ctx.timesteps) or ctx.image_latents is None:
            raise ValueError("Invalid trajectory length or missing reference image.")
        n, nt = ctx.latents.size(1), ctx.prompt_embeds.size(1)
        scale = ctx.pipe.vae_scale_factor * 2
        grid = Grid(ctx.height // scale, ctx.width // scale)
        ids = ctx.latent_ids
        if grid.h * grid.w != n or ids.ndim != 2 or ctx.text_ids.ndim != 2:
            raise ValueError("Unexpected packed FLUX token grid or ID shape.")
        centers = grid.pool(ids[:n].float()[None])[0]
        rope = model.pos_embed(torch.cat((ctx.text_ids.float(), centers, ids[n:].float())))
        target = slice(nt, nt + n)
        previous = None
        for step, t in enumerate(ctx.timesteps[:self.through], 1):
            inputs = dict(hidden_states=torch.cat((ctx.latents, ctx.image_latents), 1),
                          timestep=t.expand(1).to(ctx.latents.dtype) / 1000, guidance=ctx.guidance,
                          pooled_projections=ctx.pooled_prompt_embeds, encoder_hidden_states=ctx.prompt_embeds,
                          txt_ids=ctx.text_ids, img_ids=ids, joint_attention_kwargs={}, return_dict=False)
            values = {}

            def forward(label):
                name = f"method_probe_{step}_{label}_ms"
                with ctx.profiler.stage(name, category="denoise_breakdown"):
                    return model(**inputs)[0][:, :n]

            # Capture references only. All tensor statistics run outside the timed regions.
            taps = []
            def capture(module, args, output):
                taps.append(output)

            with ExitStack() as stack:
                for module in (model.x_embedder, model.transformer_blocks[-1], blocks[11], blocks[29], blocks[-1]):
                    stack.callback(module.register_forward_hook(capture).remove)
                truth = forward("full")
            if len(taps) != 5:
                raise RuntimeError("Incomplete teacher captures.")
            h0 = taps[0][:, :n]
            h19, h31, h49, h57 = map(joint, taps[1:])
            taps.clear()
            a, b = h31 - h19, h49 - h31
            current = {"1-19": h19[:, target] - h0, "20-31": a,
                       "32-49": b, "50-57": h57[:, target] - h49[:, target]}
            if previous is not None:
                for layer, tensor in current.items():
                    old = previous[layer]
                    if layer in ("20-31", "32-49"):
                        tensor, old = tensor[:, target], old[:, target]
                    for key, value in band_stats(grid, tensor, old).items():
                        values[f"{layer}/{key}"] = value
            if step in self.steps:
                cache = (previous["20-31"], previous["32-49"])
                # A no-approximation replay detects version/layout errors and warms the path.
                modes = ("check", *MODES) if step == min(self.steps) else MODES
                for mode in modes:
                    middle = Middle(blocks, grid, nt, rope, cache, mode)
                    try:
                        model.single_transformer_blocks = nn.ModuleList([middle, *blocks[30:]])
                        velocity = forward(mode)
                    finally:
                        model.single_transformer_blocks = blocks
                    values[f"velocity/{mode}"] = rel(velocity, truth)
                    values[f"20-31/{mode}_actual"] = rel(
                        middle.a_out.float() - h19[:, target].float(),
                        h31[:, target].float() - h19[:, target].float())
                print(f"  step {step}: paired forwards submitted", flush=True)
            if values:
                self.rows.append((step, values))
            previous = current
            ctx.latents = ctx.pipe.scheduler.step(truth, t, ctx.latents, return_dict=False)[0]
        return ctx.latents

    def after_sample(self, pipe, sample_meta):
        # The engine has already finalized its CUDA events at this point.
        rows = []
        for step, values in self.rows:
            data = torch.stack(list(values.values())).cpu().tolist()
            row = dict(zip(values, data))
            if not row.get("velocity/check", 0) <= 1e-4:
                raise RuntimeError(f"Unmodified replay mismatch: {row['velocity/check']:.6g}")
            rows.append(dict(step=step, **row))
        self.rows.clear()
        return {"rows": rows}


def select_samples(root, count):
    # Standalone so this probe also runs on the pre-Idea4 branch.
    def read(split):
        with (root / f"manifest_{split}.jsonl").open(encoding="utf8") as f:
            return [json.loads(line) for line in f if line.strip()]
    used = {r["image_path"] for r in read("smoketest") + read("subset")}
    pool = read("full")
    selected = []
    while len(selected) < count:
        before = len(selected)
        for category in sorted({r["category"] for r in pool}):
            for r in pool:
                if r["category"] == category and r["image_path"] not in used:
                    selected.append(r)
                    used.add(r["image_path"])
                    break
            if len(selected) == count:
                return selected
        if len(selected) == before:
            raise ValueError("Not enough distinct held-out images.")


def summarize(samples):
    rows = [r for s in samples for r in s["rows"]]
    paired = [r for r in rows if "velocity/hf_skip" in r]
    summary = {}
    for label, selected in (("paired", paired), ("early", [r for r in rows if r["step"] <= 7]),
                            ("middle", [r for r in rows if 7 < r["step"] <= 35]),
                            ("late", [r for r in rows if r["step"] > 35])):
        if selected:
            summary[label] = {k: mean(r[k] for r in selected) for k in selected[0]
                              if k != "step" and "/" in k and not k.startswith("ms/")
                              and all(k in r for r in selected)}
    summary["median_ms"] = {m: median(r["ms/" + m] for r in paired) for m in ("full", *MODES)}
    summary["median_saved_fraction"] = {
        m: median(1 - r["ms/" + m] / r["ms/full"] for r in paired) for m in ("full", *MODES)
    }
    summary["hf_beats_pool"] = sum(r["velocity/hf_skip"] < r["velocity/pool_skip"] for r in paired)
    summary["hf_beats_reuse"] = sum(r["velocity/hf_skip"] < r["velocity/reuse_ab"] for r in paired)
    summary["pairs"] = len(paired)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--steps", type=int, nargs="+", default=[2, 4, 6], help="1-based paired steps")
    parser.add_argument("--through", type=int, help="last teacher step (default: last paired step)")
    parser.add_argument("--data-root", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cfg = load_config("configs/methods/slh.yaml")
    steps = sorted(set(args.steps))
    through = args.through if args.through is not None else max(steps)
    if args.num_samples < 1 or not (2 <= min(steps) <= max(steps) <= through <= cfg["pipeline"]["num_inference_steps"]):
        parser.error("Use positive --num-samples and 2 <= steps <= through <= schedule length.")
    root = args.data_root / "kontext_bench"
    selected = select_samples(root, args.num_samples)
    for row in selected:
        if not (root / row["image_path"]).is_file():
            raise FileNotFoundError(root / row["image_path"])
    out = args.out or Path("outputs") / f"pool_depth_{datetime.now():%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    from src.engine.builder import build_base_pipeline
    from src.engine.kontext_runner import KontextEngine
    import diffusers

    adapter = Probe(cfg, steps, through)
    engine = KontextEngine(build_base_pipeline(cfg), adapter, cfg)
    samples = []
    for i, row in enumerate(selected, 1):
        print(f"[{i}/{len(selected)}] {row['sample_id']} {row['category']}", flush=True)
        result = engine.generate(image=root / row["image_path"], prompt=row["instruction"],
                                 sample_idx=int(row["sample_idx"]), output_type="latent",
                                 enable_profiling=True, denoise_breakdown_timing=True,
                                 sample_meta={"sample_id": row["sample_id"]})
        rows = result.method_metrics["rows"]
        for r in rows:
            if r["step"] in steps:
                for m in ("full", *MODES):
                    r["ms/" + m] = result.denoise_breakdown_ms[f"method_probe_{r['step']}_{m}_ms"]
        samples.append(dict(sample_id=row["sample_id"], category=row["category"], seed=result.seed,
                            size=[result.height, result.width], peak_gb=result.peak_vram_gb, rows=rows))
        summary = summarize(samples)
        report = dict(steps=steps, through=through, schedule=cfg["pipeline"]["num_inference_steps"],
                      torch=torch.__version__, diffusers=diffusers.__version__, gpu=torch.cuda.get_device_name(),
                      samples=samples, summary=summary)
        out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        print(f"Saved {out}", flush=True)
    print("mode          velocity_rel_L2   median_DiT_ms   saved_vs_full")
    for m, ms in summary["median_ms"].items():
        print(f"{m:12}  {summary['paired'].get('velocity/' + m, 0):15.6f}  {ms:14.2f}  "
              f"{summary['median_saved_fraction'][m]:14.1%}")
    a = summary["paired"]
    print("A(20-31) residual relative L2: "
          f"reuse={a['20-31/reuse_ab_actual']:.5f} pool={a['20-31/pool_skip_actual']:.5f} "
          f"pool+HF={a['20-31/hf_skip_actual']:.5f} ideal_low+HF={a['20-31/oracle_low_hf']:.5f}")
    for label in ("paired", "early", "middle", "late"):
        if label in summary:
            band = summary[label]
            print(f"{label} A(20-31): low_delta_share={band['20-31/low_delta_share']:.2%} "
                  f"low_change={band['20-31/low_change']:.5f} high_change={band['20-31/high_change']:.5f}")
    print(f"HF wins vs pool={summary['hf_beats_pool']}/{summary['pairs']}, "
          f"vs reuse={summary['hf_beats_reuse']}/{summary['pairs']}")


if __name__ == "__main__":
    main()
