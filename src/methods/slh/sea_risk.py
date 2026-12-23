"""Causal refresh decisions for SeaCache. Each sample starts with empty gain history."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .core import ImageGrid

REGIONS = ("full", "edit", "bg")
DEFAULT_MODES = ("raw", "global", "asymmetric", "hybrid")
MODES = (*DEFAULT_MODES, "blend")


def align_reference(ctx, grid):
    ref = ctx.image_latents
    if ref is None or ctx.latents.shape[0] != 1 or ctx.do_true_cfg or ctx.joint_attention_kwargs:
        raise ValueError("Use single-image Kontext editing with distilled guidance and default attention.")
    source = ImageGrid.from_ids(ctx.latent_ids[grid.size :])
    if source == grid:
        return ref.float()
    image = ref.float().transpose(1, 2).reshape(1, -1, source.height, source.width)
    image = F.interpolate(image, (grid.height, grid.width), mode="bilinear", align_corners=False)
    return image.flatten(2).transpose(1, 2)


def region_weights(x, velocity, sigma, reference):
    clean = x.float() - sigma * velocity.float()
    distance = 1 - F.cosine_similarity(clean, reference, dim=-1, eps=1e-6)
    edit = ((distance - 0.08) / 0.37).clamp(0, 1).flatten()
    return torch.stack([edit, 1 - edit])


def spatial_correspondence(x, velocity, sigma, reference):
    """Aligned cosine minus its expectation under a uniform token permutation.

    The expected shuffled dot product equals the dot product of the two
    spatial means. No RNG, pairwise similarity matrix or host transfer.
    """
    clean = F.normalize(x.float() - sigma * velocity.float(), dim=-1, eps=1e-6)
    ref = F.normalize(reference.float(), dim=-1, eps=1e-6)
    return ((clean - clean.mean(dim=1, keepdim=True)) * ref).sum(dim=-1).mean()


def spatial_confidence(score, bounds):
    low, high = bounds
    if not math.isfinite(score):
        return 0.0
    return min(1.0, max(0.0, (score - low) / (high - low)))


def spatial_trend_gate(scores, bounds):
    """Hard gate using the five dense observations, fixed for the rest of this image."""
    _, c2, c3, c4, c5 = scores
    if not all(map(math.isfinite, scores)):
        return 0.0, None  # Same non-finite fallback as the continuous gate.
    trend = ((c4 + c5) - (c2 + c3)) / 2
    weak = sum(scores) / 5 < (bounds[0] + bounds[1]) / 2
    return (0.0 if weak and trend > 0 else 1.0), trend


def regional_l1(current, reference, weights):
    """Inputs are [tokens, channels], weights [2, tokens]."""
    return distances(current, reference, weights)[1:]


class Risk:
    """All predictions use only completed intervals of this image."""

    def __init__(self, mode, ema=0.5, loss_ema=0.5, min_mass=0.05):
        if mode not in DEFAULT_MODES[1:] or not (0 < ema <= 1 and 0 < loss_ema <= 1 and 0 < min_mass < 0.5):
            raise ValueError("Invalid SEA mode, EMA or region mass.")
        self.mode, self.ema, self.loss_ema, self.min_mass = mode, ema, loss_ema, min_mass
        self.gains = {}
        self.bg_losses = None

    def split(self, mass):
        return self.mode != "global" and self.min_mass <= mass <= 1 - self.min_mass

    @property
    def local_bg(self):
        return self.mode == "hybrid" and self.bg_losses is not None and self.bg_losses[1] < self.bg_losses[0]

    def score(self, distance, mass):
        g = self.gains.get("full")
        if g is None:
            return None  # cold start: use the original SEA threshold
        if not self.split(mass):
            return g * distance["full"]
        edit = self.gains.get("edit", g) * distance["edit"]
        bg = (self.gains["bg"] if self.local_bg else g) * distance["bg"]
        return 0.5 * (edit + bg)

    def observe(self, distance, error, mass):
        split = self.split(mass)
        if not split:
            self.gains.pop("edit", None)
            self.gains.pop("bg", None)
            self.bg_losses = None
        elif self.mode == "hybrid" and "bg" in self.gains and "full" in self.gains:
            # Grade both forecasts before incorporating the current observation.
            d = distance["bg"]
            if d > 1e-8 and math.isfinite(d) and math.isfinite(error["bg"]):
                losses = [abs(error["bg"] - self.gains[k] * d) for k in ("full", "bg")]
                if self.bg_losses is None:
                    self.bg_losses = losses
                else:
                    self.bg_losses = [
                        old + self.loss_ema * (new - old) for old, new in zip(self.bg_losses, losses)
                    ]
        for key in REGIONS if split else ("full",):
            d = distance[key]
            if d > 1e-8 and math.isfinite(d) and math.isfinite(error[key]):
                gain = error[key] / d
                old = self.gains.get(key, gain)
                self.gains[key] = old + self.ema * (gain - old)


class BlendedRisk(Risk):
    """Keep Hybrid's causal estimator, but retain the original SEA distance in the decision."""

    def __init__(self, ema, loss_ema, min_mass, beta, raw_scale, hybrid_scale, cap=None):
        super().__init__("hybrid", ema, loss_ema, min_mass)
        if not 0 <= beta <= 1 or not all(math.isfinite(v) and v > 0 for v in (raw_scale, hybrid_scale)):
            raise ValueError("Blend needs beta in [0,1] and positive SEA and Hybrid scales.")
        if cap is not None and (not math.isfinite(cap) or cap < 1):
            raise ValueError("Blend cap must be a finite gamma >= 1.")
        self.beta = beta
        self.raw_scale = raw_scale
        self.hybrid_scale = hybrid_scale
        self.cap = cap

    def components(self, distance, mass, trend_scale=1.0, *, hybrid_distance=None):
        """Normalize each branch separately. Only Hybrid follows the gain trend."""
        raw = distance["full"] / self.raw_scale
        prediction = super().score(distance if hybrid_distance is None else hybrid_distance, mass)
        hybrid = None if prediction is None else prediction * trend_scale / self.hybrid_scale
        return raw, hybrid

    def score(self, distance, mass, trend_scale=1.0, *, hybrid_distance=None):
        raw, hybrid = self.components(distance, mass, trend_scale, hybrid_distance=hybrid_distance)
        if self.beta == 0:
            return raw
        if hybrid is None:
            return None  # Until the first observed gain, keep the logged SEA cold start.
        blended = (1 - self.beta) * raw + self.beta * hybrid
        if self.cap is None:
            return blended
        return max(blended, raw / self.cap, hybrid / self.cap)


def distances(current, reference, weights):
    """Compute global and optional regional ratios with one channel reduction."""
    diff = (current.float() - reference.float()).abs().mean(dim=-1)
    scale = reference.float().abs().mean(dim=-1)
    full = diff.mean() / scale.mean().clamp_min(1e-12)
    if weights is None:
        return full.reshape(1)
    return torch.cat([full.reshape(1), (weights @ diff) / (weights @ scale).clamp_min(1e-12)])


class BudgetFeedback:
    """Run a virtual raw SEA counter on the same indicators, with its own resets."""

    def __init__(self, eta, virtual_threshold):
        if not 0 < eta < 0.5 or not math.isfinite(virtual_threshold) or virtual_threshold <= 0:
            raise ValueError("Expected 0 < budget eta < 0.5 and a positive finite virtual SEA threshold.")
        self.eta = eta
        self.virtual_threshold = virtual_threshold
        self.distance = 0.0
        self.virtual_steps = [1]  # Both policies force the first and final steps.
        self.balance = 0
        self.advanced = []
        self.deferred = []

    def decide(self, step, delta, score, base_refresh):
        # Compute the decision before either policy counts the current step.
        self.previous_balance = self.balance
        self.cutoff = 1.0 + self.eta * max(-2, min(2, self.previous_balance))
        actual = base_refresh  # Retain raw cold start and non-finite fallback.
        if score is not None and math.isfinite(score):
            actual = score >= self.cutoff
            if actual != base_refresh:
                (self.advanced if actual else self.deferred).append(step)

        self.distance += delta
        virtual = not math.isfinite(self.distance) or self.distance >= self.virtual_threshold
        if virtual:
            self.virtual_steps.append(step)
            self.distance = 0.0
        self.balance += int(actual) - int(virtual)
        return actual

    def metrics(self, terminal):
        return dict(
            sea_budget_eta=self.eta,
            sea_virtual_threshold=self.virtual_threshold,
            sea_virtual_steps=[*self.virtual_steps, terminal],
            sea_advanced_steps=self.advanced,
            sea_deferred_steps=self.deferred,
        )


def trend_distance(distance, trend, step):
    """Apply g(t) to the whole interval distance, never to individual increments."""
    if trend is None:
        return distance
    return {key: value * trend[step] for key, value in distance.items()}


def add_weighted(total, delta, weight):
    """Accumulate each region on the current anchor's mask, including the refresh step."""
    for key, value in delta.items():
        total[key] = total.get(key, 0.0) + weight * value


class SeaController:
    def __init__(self, ctx, grid, params):
        mode = params["sea_mode"]
        settings = (
            float(params.get("sea_ema", 0.5)),
            float(params.get("sea_loss_ema", 0.5)),
            float(params.get("sea_min_mass", 0.05)),
        )
        cap = params.get("sea_cap_gamma")
        cap = None if cap is None else float(cap)
        if mode == "blend":
            self.risk = BlendedRisk(
                *settings,
                float(params.get("sea_beta", 0.5)),
                float(params.get("sea_raw_scale") or 0),
                float(params.get("sea_hybrid_scale") or 0),
                cap=cap,
            )
        else:
            if cap is not None:
                raise ValueError("sea_cap_gamma only applies to sea_mode=blend.")
            self.risk = Risk(mode, *settings)
        self.raw_threshold = float(params.get("threshold", 0.45))
        self.threshold = float(params["sea_risk_threshold"])
        self.spatial_bounds = params.get("sea_spatial_bounds")
        self.use_spatial_trend = params.get("sea_spatial_trend", False)
        self.spatial_delta = None
        if self.spatial_bounds is not None:
            self.prefix = int(params.get("sea_prefix", 1))
            bounds = self.spatial_bounds
            if (
                mode != "blend" or cap is not None or params.get("sea_budget_eta")
                or self.threshold != 1 or not 0 < self.raw_threshold < math.inf
                or not 1 <= self.prefix < len(ctx.timesteps) - 1
            ):
                raise ValueError(
                    "Spatial confidence needs uncapped normalized Blend, a positive "
                    "raw threshold and a post-prefix decision without budget feedback."
                )
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError("sea_spatial_bounds must be [low, high].")
            low, high = map(float, bounds)
            if not -1 <= low < high <= 1:
                raise ValueError("Require -1 <= spatial low < high <= 1.")
            self.spatial_bounds = (low, high)
            self.spatial_scores = []
            self.confidence = None
        self.trend = params.get("sea_gain_trend")
        self.step_weights = params.get("sea_step_weights")
        if self.trend is not None and self.step_weights is not None:
            raise ValueError("Choose either endpoint Trend or per-step weighting.")
        curve = self.trend if self.trend is not None else self.step_weights
        if curve is not None:
            curve = tuple(map(float, curve))
            if (
                mode not in ("hybrid", "blend")
                or len(curve) != len(ctx.timesteps) + 1
                or not all(math.isfinite(g) and g > 0 for g in curve)
            ):
                raise ValueError("Hybrid needs a positive one-based gain trend matching the step count.")
            if self.step_weights is not None:
                self.step_weights = curve
            else:
                self.trend = curve
        self.weighted_distance = {} if self.step_weights is not None else None
        self.budget_feedback = None
        eta = float(params.get("sea_budget_eta", 0.0))
        if eta:
            if mode != "blend" or cap is not None or self.threshold != 1 or not 0 < self.risk.beta < 1:
                raise ValueError("Budget feedback requires normalized uncapped Blend with 0 < beta < 1.")
            self.budget_feedback = BudgetFeedback(eta, float(params.get("sea_virtual_threshold") or 0))
        if ctx.latents.shape[0] != 1 or ctx.do_true_cfg:
            raise ValueError("Online SEA calibration requires batch 1 and distilled guidance.")
        self.reference = align_reference(ctx, grid) if mode != "global" else None
        self.weights = self.pending = None
        self.mass = 0.0
        self.distance = {}
        self.split_steps = self.local_bg_steps = 0

    def refreshed(self, x, velocity, sigma, proposal):
        # Defer the tiny host transfer until the next threshold decision.
        values = []
        if proposal is not None:
            values.append(distances(proposal[0], velocity[0], self.weights))
        if self.reference is not None:
            if self.spatial_bounds is not None and len(self.spatial_scores) < self.prefix:
                # Before mass, after any pending error. Consume on the next normal SEA transfer.
                values.append(spatial_correspondence(x, velocity, sigma, self.reference).reshape(1))
            self.weights = region_weights(x, velocity, sigma, self.reference)
            values.append(self.weights[0].mean().reshape(1))
        self.pending = torch.cat(values) if values else None

    def spatial_metrics(self):
        score = sum(self.spatial_scores) / self.prefix
        metrics = dict(
            sea_spatial_mean=score if math.isfinite(score) else None,
            sea_spatial_prefix=[s if math.isfinite(s) else None for s in self.spatial_scores],
            sea_spatial_confidence=self.confidence,
            sea_effective_beta=self.confidence * self.risk.beta,
        )
        if self.use_spatial_trend:
            metrics["sea_spatial_delta"] = self.spatial_delta
            metrics["sea_spatial_route"] = "blend" if self.confidence else "raw"
        return metrics

    def decide(self, current, previous, step):
        delta = distances(current.flatten(2)[0].T, previous.flatten(2)[0].T, self.weights)
        packed = delta if self.pending is None else torch.cat([delta, self.pending])
        values = packed.tolist()
        n = delta.numel()
        if self.pending is not None:
            if self.distance:
                # Old distances, old anchor mask, refresh error on that same mask.
                # The pending error was measured on the previous refresh step.
                observed = self.weighted_distance
                if observed is None:
                    observed = trend_distance(self.distance, self.trend, step - 1)
                self.risk.observe(observed, dict(zip(REGIONS, values[n : n + n])), self.mass)
            self.distance = {}
            if self.weighted_distance is not None:
                self.weighted_distance.clear()
            if self.weights is not None:
                self.mass = values[-1]
            if self.spatial_bounds is not None and len(self.spatial_scores) < self.prefix:
                self.spatial_scores.append(values[-2])
                if len(self.spatial_scores) == self.prefix:
                    if self.use_spatial_trend:
                        self.confidence, self.spatial_delta = spatial_trend_gate(
                            self.spatial_scores, self.spatial_bounds
                        )
                    else:
                        self.confidence = spatial_confidence(
                            sum(self.spatial_scores) / self.prefix, self.spatial_bounds
                        )
            self.pending = None
        for key, change in zip(REGIONS, values[:n]):
            self.distance[key] = self.distance.get(key, 0.0) + change
        if self.step_weights is not None:
            add_weighted(self.weighted_distance, dict(zip(REGIONS, values[:n])), self.step_weights[step])
        if isinstance(self.risk, BlendedRisk):
            scale = self.trend[step] if self.trend is not None else 1.0
            score = self.risk.score(self.distance, self.mass, scale, hybrid_distance=self.weighted_distance)
        elif self.weighted_distance is not None:
            score = self.risk.score(self.weighted_distance, self.mass)
        else:
            score = self.risk.score(trend_distance(self.distance, self.trend, step), self.mass)
        if self.spatial_bounds is not None and self.confidence is not None and self.confidence < 1:
            # Weak correspondence uses the standalone SEA threshold, not Blend's
            # raw_scale. The already executed prefix is common to both endpoints.
            raw = self.distance["full"] / self.raw_threshold
            w = self.confidence
            score = raw if w == 0 or score is None else (1 - w) * raw + w * score
        if score is None:
            refresh = not math.isfinite(self.distance["full"]) or self.distance["full"] >= self.raw_threshold
        else:
            if self.risk.split(self.mass):
                self.split_steps += 1
                self.local_bg_steps += int(self.risk.local_bg)
            refresh = not math.isfinite(score) or score >= self.threshold
        if self.budget_feedback is not None:
            return self.budget_feedback.decide(step, values[0], score, refresh)
        return refresh
