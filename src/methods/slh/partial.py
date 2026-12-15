"""Partial velocity observations inside SeaPoST intervals, using the probe's reuse_ab path."""

from __future__ import annotations

from contextlib import ExitStack

import torch
from torch import nn

from .core import refresh


def plan_observations(anchors: set[int], weights: dict) -> dict[int, tuple[int, float]]:
    """Map each left anchor to its observation. Only the config uses one-based indices."""
    if not isinstance(weights, dict) or not weights:
        raise ValueError("partial_weights must map one-based steps to weights, e.g. {48: 1.0}.")
    plan = {}
    for step, weight in weights.items():
        if type(step) is not int or type(weight) not in (int, float) or not 0 < weight <= 1:
            raise ValueError("Expected integer partial steps with 0 < weight <= 1.")
        m = step - 1
        if m in anchors or not min(anchors) < m < max(anchors):
            raise ValueError(f"Partial step {step} must be strictly between two full PVR anchors.")
        a = max(k for k in anchors if k < m)
        if a in plan:
            raise ValueError(f"Only one partial observation is supported after anchor {a + 1}.")
        plan[a] = (m, float(weight))
    return plan


def capture_anchor(ctx, x, t, residuals):
    """Run one normal refresh and retain two residuals, including text and reference tokens."""
    model = ctx.pipe.transformer
    blocks = model.single_transformer_blocks
    taps = []

    def capture(module, args, output):
        # Diffusers versions return either packed tokens or (text, image).
        taps.append(output if torch.is_tensor(output) else torch.cat(output, dim=1))

    with ExitStack() as stack:
        for layer in (model.transformer_blocks[-1], blocks[11], blocks[29]):
            stack.callback(layer.register_forward_hook(capture).remove)
        velocity = refresh(ctx, x, t, residuals)
    h19, h31, h49 = taps
    return velocity, (h31 - h19, h49 - h31)


class _ReuseMiddle(nn.Module):
    def __init__(self, residuals):
        super().__init__()
        self.first, self.second = residuals

    def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
        # Preserve the two BF16 additions used by the calibration probe.
        if encoder_hidden_states is None:
            return hidden_states + self.first + self.second
        nt = encoder_hidden_states.shape[1]
        tokens = torch.cat((encoder_hidden_states, hidden_states), dim=1)
        out = tokens + self.first + self.second
        return out[:, :nt], out[:, nt:]


def observe_velocity(ctx, x, t, middle):
    """Recompute layers 1-19 and 50-57 without replacing the full anchor's outer residual."""
    model = ctx.pipe.transformer
    original = model.single_transformer_blocks
    try:
        model.single_transformer_blocks = nn.ModuleList([_ReuseMiddle(middle), *original[30:]])
        return refresh(ctx, x, t, None)
    finally:
        model.single_transformer_blocks = original
