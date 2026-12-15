"""Regression tests for late partial observations. No weights or dataset required."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src.config import load_config
from src.methods.base import DenoiseContext
from .adapter import Adapter
from .core import smooth_endpoint
from .partial import observe_velocity, plan_observations
from .pvr import PVRProfile
from .test_idea4 import FlowMatchEulerDiscreteScheduler, ToyTransformer


ANCHORS = [1, 2, 3, 4, 5, 6, 7, 11, 16, 28, 36, 43, 47, 50]


def make_adapter(variant, weights=None):
    # Give each desired anchor a distinctively large diagonal variance.
    diag = np.ones(50)
    diag[np.array(ANCHORS) - 1] = 100
    pvr = PVRProfile(50, np.diag(diag), np.linspace(1, 0, 51).tolist())
    overrides = [f"method.params.variant={variant}", "method.params.budget_steps=14"]
    if weights:
        overrides.append(f"method.params.partial_weights={weights}")
    cfg = load_config(Path(__file__).resolve().parents[3] / "configs/methods/slh.yaml", overrides)
    with patch.object(PVRProfile, "load", return_value=pvr):
        return Adapter(cfg)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, hidden_states, temb, encoder_hidden_states=None):
        self.calls += 1
        y = hidden_states + (hidden_states + temb).sin() * 0.03
        if encoder_hidden_states is None:
            return y
        return encoder_hidden_states + temb * 0.01, y


class TinyFlux(ToyTransformer):
    def __init__(self, separate):
        super().__init__()
        self.separate = separate
        self.transformer_blocks = nn.ModuleList(Block() for _ in range(19))
        self.single_transformer_blocks = nn.ModuleList(Block() for _ in range(38))

    def forward(self, hidden_states, encoder_hidden_states, timestep, **kwargs):
        x, text = self.x_embedder(hidden_states), encoder_hidden_states
        for block in self.transformer_blocks:
            text, x = block(x, temb=timestep, encoder_hidden_states=text)
        if self.separate:
            for block in self.single_transformer_blocks:
                text, x = block(hidden_states=x, temb=timestep, encoder_hidden_states=text)
        else:
            x = torch.cat((text, x), 1)
            for block in self.single_transformer_blocks:
                x = block(hidden_states=x, temb=timestep)
            x = x[:, text.size(1):]
        return (self.norm_out(x, timestep),)


@torch.no_grad()
def run_sample(adapter, separate, seed=42, device="cpu", dtype=torch.float32):
    net = TinyFlux(separate)
    original = net.single_transformer_blocks
    scheduler = FlowMatchEulerDiscreteScheduler(50)
    pipe = SimpleNamespace(transformer=net, scheduler=scheduler)
    x = torch.randn((1, 8, 4), generator=torch.Generator().manual_seed(seed)).to(device, dtype)
    ctx = DenoiseContext(pipe, {}, scheduler.sigmas[:-1].to(device) * 1000, 50,
                         x, x.clone(), None, x[:, :3], x, None, None)
    adapter.setup(pipe, adapter.cfg)
    adapter.before_sample(pipe, {})
    states = []
    for i, t in enumerate(ctx.timesteps):
        ctx.latents = adapter.denoise_step(i, t, ctx).to(dtype)
        states.append(ctx.latents)
    assert scheduler.index == 50 and net.single_transformer_blocks is original
    metrics = adapter.after_sample(pipe, {})
    assert all(b.calls == 14 for b in original[:30])
    assert all(b.calls == 14 + len(metrics.get("partial_steps", [])) for b in original[30:])
    assert not any(b._forward_hooks or b._forward_pre_hooks for b in net.modules())
    return torch.stack(states), metrics


class TestPartial(unittest.TestCase):
    def test_trajectory_and_sample_isolation(self):
        base, _ = run_sample(make_adapter("seapost_base"), True)
        for separate in (True, False):
            for weights, steps, right in [("{48: 1.0}", [48], 50), (None, [45, 48], 47)]:
                adapter = make_adapter("partial_post", weights)
                states, metrics = run_sample(adapter, separate)
                self.assertEqual(metrics["refresh_steps"], ANCHORS)
                self.assertEqual(metrics["partial_steps"], steps)
                self.assertEqual(metrics["skipped_steps"], 36 - len(steps))
                self.assertEqual(metrics["smoothed_steps"], 36)
                self.assertEqual(metrics["refresh_ratio"], 14 / 50)
                # Observations cannot affect any provisional state before the right anchor.
                self.assertTrue(torch.equal(states[:right - 1], base[:right - 1]))
                self.assertFalse(torch.equal(states[right - 1], base[right - 1]))
                run_sample(adapter, separate, seed=21)
                again, _ = run_sample(adapter, separate)
                self.assertTrue(torch.equal(states, again))

    def test_piecewise_replay(self):
        # Nonuniform sigma steps, with m off-center. Compute the two line segments directly.
        sigmas = [1, .95, .80, .66, .40, .12, 0]
        proposals = [(k, torch.tensor([2.0 * k])) for k in range(1, 5)]
        x, end, part = torch.tensor([1.]), torch.tensor([4.]), torch.tensor([7.])
        for weight in (.5, 1.):
            actual = smooth_endpoint(x, proposals, 0, 5, end, sigmas, (2, weight, part))
            expected = x
            for k, v in proposals:
                piece = 3 * k / 2 if k <= 2 else 3 + (k - 2) / 3
                u = v + (1 - weight) * (4 * k / 5) + weight * piece
                expected = expected + (sigmas[k+1] - sigmas[k]) * u
            torch.testing.assert_close(actual, expected)

    def test_reject_invalid_steps(self):
        for weights in ({}, {47: 1}, {45: .5, 46: 1}, {48: 1.1}, {51: 1}):
            with self.assertRaises(ValueError):
                plan_observations({42, 46, 49}, weights)

    def test_restore_on_failed_forward(self):
        model = TinyFlux(True)
        original = model.single_transformer_blocks
        ctx = SimpleNamespace(pipe=SimpleNamespace(transformer=model))
        with patch("src.methods.slh.partial.refresh", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                observe_velocity(ctx, None, None, (None, None))
        self.assertIs(model.single_transformer_blocks, original)
