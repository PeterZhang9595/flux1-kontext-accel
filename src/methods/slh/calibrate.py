"""Offline cost measurement for the SeaPoST interval planner. No inference-time probes."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.methods.base import BaseAdapter
from .core import get_sigmas, predict_cached, refresh, smooth_endpoint
from .idea4 import Costs, exposure_squared, validate_schedule


def select_calibration_samples(data_dir: Path, num_samples: int):
    """Round-robin categories, excluding all evaluation sources, even with other prompts."""

    def rows(split):
        with (data_dir / f"manifest_{split}.jsonl").open(encoding="utf8") as f:
            return [json.loads(line) for line in f if line.strip()]

    excluded = rows("smoketest") + rows("subset")
    used = {r["image_path"] for r in excluded}
    ids = {r["sample_id"] for r in excluded}
    groups = defaultdict(list)
    for row in rows("full"):
        if row["sample_id"] not in ids and row["image_path"] not in used:
            groups[row.get("category", "default")].append(row)
    selected = []
    for _ in range(num_samples):
        before = len(selected)
        for category in sorted(groups):
            for row in groups[category]:
                if row["image_path"] not in used:
                    used.add(row["image_path"])
                    selected.append(row)
                    break
            if len(selected) == num_samples:
                return selected
        if len(selected) == before:
            break
    raise ValueError(f"Requested {num_samples} samples, found {len(selected)} distinct held-out sources.")


@dataclass
class Window:
    a: int
    residuals: dict[str, torch.Tensor]
    start: torch.Tensor  # x*_{a+1}
    x: torch.Tensor  # provisional x_b, before replay
    proposals: list = field(default_factory=list)


class Recorder(BaseAdapter):
    """Extend all open intervals one cached step per teacher step. O(max_gap) live residuals."""

    def __init__(self, cfg, prefix=7, max_gap=8, endpoint_mode="teacher"):
        super().__init__(cfg)
        if prefix < 1 or max_gap < 1 or endpoint_mode not in ("teacher", "exact"):
            raise ValueError("Invalid prefix, maximum gap or endpoint mode.")
        self.prefix = prefix
        self.gap = max_gap
        self.mode = endpoint_mode
        self.count = 0

    def before_sample(self, pipe, sample_meta):
        super().before_sample(pipe, sample_meta)
        self.windows = []
        self.velocities = []

    def denoise_step(self, step_idx, timestep, ctx):
        b = step_idx
        n = len(ctx.timesteps)
        if b == 0:
            if ctx.joint_attention_kwargs or self.prefix > n or ctx.latents.shape[0] != 1:
                raise ValueError(
                    "Expected single-image SLH sampling with default attention and a valid prefix."
                )
            self.sigmas = get_sigmas(ctx)
            self.post = torch.zeros((n, self.gap + 1), device=ctx.latents.device)
            self.shift = torch.zeros_like(self.post)
        x = ctx.latents
        t = timestep.expand(x.shape[0]).to(x.dtype) / 1000
        residuals = {}
        teacher = refresh(ctx, x, t, residuals)
        self.velocities.append(teacher)
        scheduler = ctx.pipe.scheduler
        keep = []
        for w in self.windows:
            gap = b - w.a
            prediction = predict_cached(ctx, w.x, t, w.residuals)
            if gap > 1:
                # Only exact mode pays for f(x_tilde_b) on each candidate edge.
                right = teacher if self.mode == "teacher" else refresh(ctx, w.x, t, {})
                corrected = smooth_endpoint(w.start, w.proposals, w.a, b, right - prediction, self.sigmas)
                self.post[b, gap] = (corrected.float() - x.float()).square().mean()
                self.shift[b, gap] = (corrected.float() - w.x.float()).square().mean()
            if gap < self.gap and b < n - 1:
                # The scheduler's cursor is still at b. Never advance the teacher or
                # propagate a replayed endpoint into a *longer* edge from the same a.
                w.x = copy(scheduler).step(prediction, timestep, w.x, return_dict=False)[0]
                w.proposals.append((b, prediction))
                keep.append(w)
        result = scheduler.step(teacher, timestep, x, return_dict=False)[0]
        if b >= self.prefix - 1 and b + 2 < n and self.gap > 1:
            keep.append(Window(b, residuals, result, result))
        self.windows = keep
        return result

    def after_sample(self, pipe, sample_meta):
        if len(self.velocities) != len(self.sigmas) - 1:
            raise ValueError("Incomplete calibration trajectory.")
        post = self.post.double().cpu().numpy()
        shift = self.shift.double().cpu().numpy()
        # Dynamic shifting may change with image size. Average products, not factors.
        stale = shift[:, :, None] * exposure_squared(self.sigmas, self.gap)[:, None, :]
        velocities = torch.cat(self.velocities, dim=0).float()
        centered = (velocities - velocities.mean(dim=1, keepdim=True)).flatten(1).double().cpu()
        kernel = (centered @ centered.T).numpy() / centered.shape[1]
        if self.count == 0:
            self.ref_sigmas = self.sigmas
            self.post_sum = np.zeros_like(post)
            self.stale_sum = np.zeros_like(stale)
            self.kernel_sum = np.zeros_like(kernel)
        self.post_sum += post
        self.stale_sum += stale
        self.kernel_sum += kernel
        self.count += 1
        del self.post, self.shift
        self.windows.clear()
        self.velocities.clear()
        return {"recorded": self.count}

    def save(self, path: Path, metadata):
        if not self.count:
            raise ValueError("No calibration trajectories.")
        costs = Costs(self.post_sum / self.count, self.stale_sum / self.count, self.prefix)
        data = dict(
            format="slh_idea4_v1",
            num_steps=len(self.ref_sigmas) - 1,
            max_gap=self.gap,
            dense_prefix=self.prefix,
            endpoint_mode=self.mode,
            post=costs.post.tolist(),
            stale=costs.stale.tolist(),
            kernel_full=(self.kernel_sum / self.count).tolist(),
            sigmas=self.ref_sigmas,
            num_samples=self.count,
            metadata=metadata,
        )
        serialized = json.dumps(data, allow_nan=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized, encoding="utf8")
        return costs


def preview(costs, budget, prefix, weight):
    base = costs.solve(budget, prefix, 0.0)
    penalized = costs.solve(budget, prefix, weight)
    for name, anchors in [("idea2", base), ("idea4", penalized)]:
        post, stale = costs.score(anchors)
        print(f"{name}: {[i+1 for i in anchors]}  post={post:.6g} stale={stale:.6g}")
    if base == penalized:
        print("Identical schedules. Skip duplicate inference at this lambda.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/methods/slh.yaml")
    parser.add_argument("--dataset", default="kontext_bench")
    parser.add_argument("--data-root", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--max-gap", type=int, default=8)
    parser.add_argument("--dense-prefix", type=int, default=7)
    parser.add_argument("--budget-steps", type=int, default=16)
    parser.add_argument("--stale-lambda", type=float, default=1.0)
    parser.add_argument(
        "--endpoint-mode",
        choices=("teacher", "exact"),
        default="teacher",
        help="exact needs an extra full DiT call for each nontrivial interval",
    )
    parser.add_argument("--out", type=Path, default=Path("src/methods/slh/profiles/kontext_idea4.json"))
    parser.add_argument("--preview", action="store_true", help="Only solve using an existing --out profile.")
    args = parser.parse_args()
    if args.preview:
        preview(Costs.load(args.out), args.budget_steps, args.dense_prefix, args.stale_lambda)
        return
    cfg = load_config(args.config)
    recorder = Recorder(cfg, args.dense_prefix, args.max_gap, args.endpoint_mode)
    n = int(cfg["pipeline"]["num_inference_steps"])
    if args.max_gap >= n:
        parser.error("--max-gap must be smaller than the number of steps")
    if args.out.name == "kontext_pvr.json" and args.out.exists():
        parser.error("Choose a separate output file to protect the original PVR profile.")
    validate_schedule(
        n, args.max_gap, args.dense_prefix, args.budget_steps, args.dense_prefix, args.stale_lambda
    )
    data_dir = args.data_root / args.dataset
    samples = select_calibration_samples(data_dir, args.num_samples)
    for row in samples:
        if not (data_dir / row["image_path"]).is_file():
            raise FileNotFoundError(data_dir / row["image_path"])
    from src.engine.builder import build_base_pipeline
    from src.engine.kontext_runner import KontextEngine

    engine = KontextEngine(pipe=build_base_pipeline(cfg), adapter=recorder, cfg=cfg)
    for i, row in enumerate(samples):
        print(f"[{i+1}/{len(samples)}] {row['sample_id']} {row.get('category', '')}", flush=True)
        engine.generate(
            image=data_dir / row["image_path"],
            prompt=row.get("instruction") or row.get("prompt", ""),
            sample_idx=int(row.get("sample_idx", i)),
            output_type="latent",
            enable_profiling=False,
            sample_meta={"sample_id": row["sample_id"]},
        )
    costs = recorder.save(args.out, dict(dataset=args.dataset, sample_ids=[r["sample_id"] for r in samples]))
    print(f"Saved {args.out} ({args.endpoint_mode})")
    preview(costs, args.budget_steps, args.dense_prefix, args.stale_lambda)


if __name__ == "__main__":
    main()
