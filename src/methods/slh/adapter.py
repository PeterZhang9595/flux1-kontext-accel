from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from src.methods.base import BaseAdapter, DenoiseContext
from .core import (
    ImageGrid,
    SeaFilter,
    embed,
    get_sigmas,
    predict_cached,
    refresh,
    relative_l1,
    smooth_endpoint,
)
from .idea4 import Costs
from .partial import capture_anchor, observe_velocity, plan_observations
from .projection import Anchor, Feedback
from .pvr import PVRProfile, select_pvr_anchors
from .replay_projection import ReplayProjection
from .sea_risk import MODES, SeaController


class Adapter(BaseAdapter):
    """SeaPoST with PVR or DP anchors and optional in-interval partial observations."""

    name = "slh"

    def __init__(self, cfg: dict[str, Any]):
        super().__init__(cfg)
        p = self.params
        self.variant = str(p.get("variant", "idea4"))
        self.budget = int(p.get("budget_steps", 16))
        self.prefix = int(p["dense_prefix"]) if p.get("dense_prefix") is not None else 7
        self.threshold = float(p.get("threshold", 0.45))
        self.stale_lambda = 0.0 if self.variant == "idea2" else float(p.get("stale_lambda", 1.0))
        if self.variant == "seacache" and (not math.isfinite(self.threshold) or self.threshold < 0):
            raise ValueError("Invalid SEA threshold.")
        self.sea_mode = p.get("sea_mode", "raw")
        self.sea_prefix = int(p.get("sea_prefix", 1))
        if p.get("sea_spatial_trend") and (self.sea_prefix != 5 or p.get("sea_spatial_bounds") is None):
            raise ValueError("sea_spatial_trend requires sea_prefix=5 and calibrated sea_spatial_bounds.")
        if p.get("sea_spatial_bounds") is not None and self.sea_mode != "blend":
            raise ValueError("Spatial confidence requires sea_mode=blend.")
        if self.sea_prefix < 1 or (self.sea_prefix > 1 and self.sea_mode not in ("hybrid", "blend")):
            raise ValueError("A forced SEA prefix requires Hybrid or Blend and a positive length.")
        if self.sea_prefix > 1 and float(p.get("sea_budget_eta", 0.0)):
            raise ValueError("SEA prefix cannot override the budget feedback counter.")
        if float(p.get("sea_budget_eta", 0.0)) and self.sea_mode != "blend":
            raise ValueError("sea_budget_eta requires sea_mode=blend.")
        if self.sea_mode not in MODES or (self.sea_mode != "raw" and self.variant != "seacache"):
            raise ValueError(f"Use sea_mode in {MODES} with variant=seacache.")
        if self.sea_mode != "raw":
            risk_threshold = float(p.get("sea_risk_threshold") or 0)
            if not math.isfinite(risk_threshold) or risk_threshold <= 0:
                raise ValueError("Set a positive sea_risk_threshold or use run_sea to estimate it.")
        self.projection_mode = p.get("projection_mode", "disabled")
        self.max_delta = float(p.get("projection_max_delta", 0.5))
        modes = ("disabled", "probe", "apply", *ReplayProjection.modes)
        if self.projection_mode not in modes or not 0 <= self.max_delta <= 1:
            raise ValueError(f"Expected projection_mode in {modes} and projection_max_delta in [0,1].")
        if self.projection_mode != "disabled" and self.variant in ("seacache", "partial_post"):
            raise ValueError("Projection requires ordinary velocity-space PoST replay.")
        self.anchors = set()
        self.partial_plan = {}
        self.n_steps = None
        self.replay = {}
        if p.get("replay_log"):
            if self.variant != "seapost_base":
                raise ValueError("replay_log is only for seapost_base, never override the DP schedule.")
            with Path(p["replay_log"]).open(encoding="utf8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.replay[row["sample_id"]] = row
            if not self.replay:
                raise ValueError("Empty replay log.")
        if self.variant in ("idea2", "idea4"):
            costs = Costs.load(p.get("idea4_profile", "src/methods/slh/profiles/kontext_idea4.json"))
            self.n_steps = costs.post.shape[0]
            self.anchors = set(costs.solve(self.budget, self.prefix, self.stale_lambda))
        elif self.variant == "fixed_post":
            steps = p.get("fixed_anchors", [])
            self.n_steps = int(cfg.get("pipeline", {}).get("num_inference_steps", 50))
            if (len(steps) != self.budget or steps != sorted(set(steps))
                    or not all(type(i) is int for i in steps)
                    or not steps or steps[0] != 1 or steps[-1] != self.n_steps
                    or not 1 <= self.prefix <= self.budget
                    or steps[:self.prefix] != list(range(1,self.prefix+1))):
                raise ValueError("fixed_anchors must match budget, prefix, first and last steps.")
            self.anchors = {i - 1 for i in steps}
        elif self.variant in ("seapost_base", "partial_post"):
            if not self.replay:
                profile = PVRProfile.load(p.get("profile_path", "src/methods/slh/profiles/kontext_pvr.json"))
                self.n_steps = profile.num_steps
                if not 1 <= self.prefix < self.budget <= self.n_steps:
                    raise ValueError("Invalid PVR prefix or budget.")
                self.anchors = set(
                    select_pvr_anchors(
                        profile.kernel_full,
                        self.budget,
                        profile.sigmas,
                        dense_prefix=self.prefix,
                        temporal_power=float(p.get("temporal_power", 0.5)),
                    )
                )
                if len(self.anchors) != self.budget:
                    raise ValueError("Baseline PVR failed to select the requested budget.")
                if self.variant == "partial_post":
                    self.partial_plan = plan_observations(self.anchors, p.get("partial_weights"))
        elif self.variant != "seacache":
            raise ValueError(f"Unsupported SLH variant {self.variant!r}.")
        self._reset_sample()

    def setup(self, pipe, cfg):
        if getattr(pipe.transformer, "is_cache_enabled", False):
            raise ValueError("Disable built-in Transformer caches for SLH.")
        if self.partial_plan:
            model = pipe.transformer
            if len(model.transformer_blocks) != 19 or len(model.single_transformer_blocks) != 38:
                raise ValueError("partial_post requires FLUX with 19 double and 38 single blocks.")

    def _reset_sample(self):
        self.feedback = None
        if self.projection_mode in ReplayProjection.modes:
            self.feedback = ReplayProjection(self.projection_mode, self.max_delta)
        elif self.projection_mode != "disabled":
            self.feedback = Feedback(self.projection_mode, self.max_delta)
        self.residuals = {}
        self.proposals = []
        self.start = None
        self.refresh_steps = []
        self.partial_steps = []
        self.middle = None
        self.observation = None
        self.skipped = self.smoothed_intervals = self.smoothed_steps = 0
        self.indicator = self.sea_filter = self.controller = None
        self.distance = 0.0
        self.replay_row = None
        self.schedule = self.anchors

    def before_sample(self, pipe, sample_meta):
        super().before_sample(pipe, sample_meta)
        self._reset_sample()
        if self.replay and sample_meta.get("sample_id") is not None:
            row = self.replay[sample_meta["sample_id"]]
            if row["seed"] != sample_meta.get("seed"):
                raise ValueError("Replay seed mismatch.")
            self.replay_row = row
            self.schedule = {i - 1 for i in row["method_metrics"]["refresh_steps"]}

    def _prepare_sample(self, ctx):
        n = len(ctx.timesteps)
        self.sigmas = get_sigmas(ctx)
        if self.n_steps is not None and n != self.n_steps:
            raise ValueError(f"Profile has {self.n_steps} steps, engine requested {n}. Recalibrate.")
        if ctx.joint_attention_kwargs:
            raise ValueError("SLH does not support custom joint attention arguments.")
        if self.feedback and ctx.latents.shape[0] != 1:
            raise ValueError("Projection currently supports one image per batch.")
        if self.partial_plan and ctx.do_true_cfg:
            raise ValueError("partial_post requires the baseline single-branch distilled guidance.")
        if self.variant == "seacache":
            if self.sea_prefix > n:
                raise ValueError("sea_prefix exceeds the number of denoising steps.")
            grid = ImageGrid.from_ids(ctx.latent_ids[: ctx.latents.shape[1]])
            self.sea_filter = SeaFilter(
                grid.height, grid.width, ctx.latents.device, float(self.params.get("power_exp", 2.0))
            )
            if self.sea_mode != "raw":
                self.controller = SeaController(ctx, grid, self.params)
        elif self.replay_row:
            row = self.replay_row
            if (row["num_inference_steps"], row["height"], row["width"]) != (n, ctx.height, ctx.width):
                raise ValueError("Replay step count or image dimensions mismatch.")
            if not {0, n - 1} <= self.schedule <= set(range(n)):
                raise ValueError("Invalid replay anchors.")
        elif self.replay:  # Untagged pipeline warmup
            self.schedule = set(range(n))

    def denoise_step(self, step_idx: int, timestep: torch.Tensor, ctx: DenoiseContext):
        if step_idx == 0:
            self._prepare_sample(ctx)

        def profile(name):
            return ctx.profiler.stage(name, category="denoise_breakdown") if ctx.profiler else nullcontext()

        x = ctx.latents
        t = timestep.expand(x.shape[0]).to(x.dtype) / 1000
        do_refresh = step_idx in self.schedule
        embedding = None
        if self.variant == "seacache":
            do_refresh = step_idx in (0, len(ctx.timesteps) - 1)
            if step_idx < len(ctx.timesteps) - 1:
                with profile("method_seacache_probe_ms"):
                    embedding = embed(ctx, x, t, ctx.pooled_prompt_embeds)
                    layer = ctx.pipe.transformer.transformer_blocks[0]
                    indicator = self.sea_filter(
                        layer.norm1(embedding[0], emb=embedding[1])[0], self.sigmas[step_idx]
                    )
                    if self.indicator is not None:
                        if self.controller is None:
                            self.distance += relative_l1(indicator, self.indicator)
                            do_refresh = self.distance >= self.threshold or not math.isfinite(self.distance)
                        else:
                            do_refresh = self.controller.decide(indicator, self.indicator, step_idx + 1)
                            # Always consume the preceding refresh observation, even inside the prefix.
                            if step_idx < self.sea_prefix:
                                do_refresh = True
                    self.indicator = indicator

        if do_refresh:
            raw = x
            replayed = bool(self.proposals)
            # Full refresh overwrites the dict entries. Keep references, not tensor copies.
            old_cache = self.residuals.copy() if replayed and self.projection_mode == "future" else None
            predicted = None
            calibrate = self.controller is not None and step_idx < len(ctx.timesteps) - 1
            if calibrate and step_idx > 0:
                with profile("method_seacache_calibrate_ms"):
                    predicted = predict_cached(ctx, x, t, self.residuals, embedding)
            if self.proposals:
                with profile("method_postdictive_smooth_ms"):
                    predicted = predict_cached(ctx, x, t, self.residuals)
            # A shared anchor can close one interval and supply the next cache.
            # Its new middle residuals must not replace the previous observation.
            if step_idx in self.partial_plan:
                velocity, self.middle = capture_anchor(ctx, x, t, self.residuals)
            else:
                velocity = refresh(ctx, x, t, self.residuals)
            if calibrate:
                with profile("method_seacache_calibrate_ms"):
                    self.controller.refreshed(x, velocity, self.sigmas[step_idx], predicted)
            if self.proposals:
                with profile("method_postdictive_smooth_ms"):
                    x = smooth_endpoint(
                        self.start,
                        self.proposals,
                        self.refresh_steps[-1] - 1,
                        step_idx,
                        velocity - predicted,
                        self.sigmas,
                        self.observation,
                    )
                self.observation = None
                self.smoothed_intervals += 1
                self.smoothed_steps += len(self.proposals)
                self.proposals.clear()
            if self.feedback is not None:
                with profile("method_projection_ms"):
                    anchor = Anchor(step_idx, raw, velocity)
                    if isinstance(self.feedback, ReplayProjection):
                        x = self.feedback.advance(
                            anchor, x, self.start, predicted, old_cache, self.sigmas, ctx, t
                        )
                    else:
                        x = self.feedback.advance(anchor, x, self.start, replayed, self.sigmas)
            self.refresh_steps.append(step_idx + 1)
            self.distance = 0.0
        else:
            with profile("denoise_dit_cond_ms"):
                velocity = predict_cached(ctx, x, t, self.residuals, embedding)
            planned = self.partial_plan.get(self.refresh_steps[-1] - 1) if self.partial_plan else None
            if planned is not None and step_idx == planned[0]:
                # Keep the ordinary cached proposal on the forward path. Only the
                # later replay may use this extra measurement; never step twice.
                partial = observe_velocity(ctx, x, t, self.middle)
                self.observation = (step_idx, planned[1], partial)
                self.middle = None
                self.partial_steps.append(step_idx + 1)
            else:
                self.skipped += 1
            if self.variant != "seacache":
                self.proposals.append((step_idx, velocity))

        with profile("denoise_scheduler_ms"):
            result = ctx.pipe.scheduler.step(velocity, timestep, x, return_dict=False)[0]
        if do_refresh:
            self.start = result
        return result

    def after_sample(self, pipe, sample_meta):
        count = len(self.refresh_steps)
        result = {
            "variant": self.variant,
            "refresh_steps": self.refresh_steps,
            "skipped_steps": self.skipped,
            "refresh_ratio": count / max(count + self.skipped + len(self.partial_steps), 1),
            "smoothed_steps": self.smoothed_steps,
            "smoothed_intervals": self.smoothed_intervals,
            "prefix_used": self.prefix if self.n_steps else None,
            "fallback_steps": 0,
        }
        if self.variant == "seacache":
            result.update(sea_mode=self.sea_mode, threshold=self.threshold, prefix_used=self.sea_prefix)
            if self.controller is not None:
                if self.controller.spatial_bounds is not None:
                    result.update(self.controller.spatial_metrics())
                result.update(
                    sea_risk_threshold=self.controller.threshold,
                    sea_ema=self.controller.risk.ema,
                    sea_trend_enabled=self.controller.trend is not None,
                    sea_integral_enabled=self.controller.step_weights is not None,
                    sea_split_steps=self.controller.split_steps,
                    sea_local_bg_steps=self.controller.local_bg_steps,
                )
                if self.params.get("sea_cap_gamma") is not None:
                    result["sea_cap_gamma"] = float(self.params["sea_cap_gamma"])
                if self.controller.budget_feedback is not None:
                    result.update(self.controller.budget_feedback.metrics(self.refresh_steps[-1]))
        if self.feedback is not None:
            result.update(projection_mode=self.projection_mode, projection=self.feedback.metrics())
        if self.variant in ("idea2", "idea4"):
            result["stale_lambda"] = self.stale_lambda
        if self.partial_plan:
            result.update(
                partial_steps=self.partial_steps,
                partial_weights={str(m + 1): w for m, w in self.partial_plan.values()},
                full_refresh_count=count,
                partial_refresh_count=len(self.partial_steps),
            )
        self._reset_sample()
        return result

    def teardown(self, pipe):
        self._reset_sample()
