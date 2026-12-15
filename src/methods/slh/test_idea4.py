"""CPU-only regression tests for anchor search, streaming replay and sample isolation."""

import itertools
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.methods.base import DenoiseContext
from .adapter import Adapter
from .calibrate import Recorder
from .idea4 import Costs, exposure_squared


class FlowMatchEulerDiscreteScheduler:
    config = SimpleNamespace(stochastic_sampling=False)

    def __init__(self, n):
        self.sigmas = torch.linspace(1, 0, n + 1).sqrt()
        self.index = 0

    def step(self, velocity, timestep, x, return_dict):
        i = self.index
        self.index += 1
        return (x + (self.sigmas[i + 1] - self.sigmas[i]) * velocity,)


class OutputNorm(torch.nn.Module):
    def forward(self, x, t):
        return x + 0.1 * t


class ToyTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.x_embedder = torch.nn.Identity()
        self.norm_out = OutputNorm()
        self.proj_out = torch.nn.Identity()

    def time_text_embed(self, t, pooled):
        return t / 1000

    def forward(self, hidden_states, timestep, **kwargs):
        self.calls += 1
        hidden = self.x_embedder(hidden_states)
        return (self.norm_out(hidden + torch.sin(hidden + timestep), timestep),)


@torch.no_grad()
def simulate(adapter, n, seed):
    pipe = SimpleNamespace(scheduler=FlowMatchEulerDiscreteScheduler(n), transformer=ToyTransformer())
    x = torch.randn((1, 4, 2), generator=torch.Generator().manual_seed(seed))
    ctx = DenoiseContext(
        pipe,
        {},
        pipe.scheduler.sigmas[:-1] * 1000,
        n,
        x,
        x.clone(),
        torch.tensor([[0, i // 2, i % 2] for i in range(4)] * 2),
        x,
        x,
        x,
        None,
    )
    adapter.before_sample(pipe, {})
    for i, t in enumerate(ctx.timesteps):
        ctx.latents = adapter.denoise_step(i, t, ctx)
    assert pipe.scheduler.index == n
    metrics = adapter.after_sample(pipe, {})
    return ctx.latents, pipe.transformer.calls, metrics


class TestIdea4(unittest.TestCase):
    def test_shortest_path_against_enumeration(self):
        rng = np.random.default_rng(4)
        post = rng.random((9, 5))
        post[:, :2] = 0
        stale = rng.random((9, 5, 5))
        stale[:, :2, :] = stale[:, :, :2] = 0
        costs = Costs(post, stale, 2)
        for weight in (0, 1, 100):
            paths = [[0, 1, *middle, 8] for middle in itertools.combinations(range(2, 8), 2)]
            values = []
            for path in paths:
                if max(np.diff(path)) <= 4:
                    values.append((np.dot(costs.score(path), [1, weight]), path))
            self.assertEqual(costs.solve(5, 2, weight), min(values)[1])
        with self.assertRaises(ValueError):
            costs.solve(3, 2, 1)
        with self.assertRaises(ValueError):
            costs.solve(5, 2, -1)

    def test_penalty_changes_route(self):
        post = np.zeros((5, 4))
        post[:, 3] = 1
        stale = np.zeros((5, 4, 4))
        stale[2, 2, 2] = 2
        costs = Costs(post, stale, 1)
        self.assertEqual(costs.solve(3, 1, 0), [0, 2, 4])
        self.assertNotEqual(costs.solve(3, 1, 1), [0, 2, 4])
        exposure = exposure_squared([1, 0.9, 0.7, 0.4, 0.2, 0], 3)
        self.assertEqual(exposure[1, 1], 0)
        self.assertAlmostEqual(exposure[1, 3], (0.3 * 2 / 3 + 0.2 / 3) ** 2)

    def test_exact_edge_matches_online_replay(self):
        recorder = Recorder({}, prefix=1, max_gap=4, endpoint_mode="exact")
        _, calls, _ = simulate(recorder, 6, 42)
        self.assertEqual(calls, 6 + 4 + 3 + 2)
        # One full step at 0, two cached steps, a full call at 3 on the drifted input.
        x = torch.randn((1, 4, 2), generator=torch.Generator().manual_seed(42))
        s = FlowMatchEulerDiscreteScheduler(6).sigmas
        t = (s * 1000) / 1000
        r = torch.sin(x + t[0])
        start = x + (s[1] - s[0]) * (x + r + 0.1 * t[0])
        true = drift = start
        proposals = []
        for k in (1, 2):
            u = drift + r + 0.1 * t[k]
            proposals.append(u)
            drift = drift + (s[k + 1] - s[k]) * u
            true = true + (s[k + 1] - s[k]) * (true + torch.sin(true + t[k]) + 0.1 * t[k])
        innov = (drift + torch.sin(drift + t[3]) + 0.1 * t[3]) - (drift + r + 0.1 * t[3])
        corrected = start
        for k, u in enumerate(proposals, 1):
            corrected = corrected + (s[k + 1] - s[k]) * (u + (k / 3) * innov)
        self.assertAlmostEqual(recorder.post_sum[3, 3], (corrected - true).square().mean().item(), places=8)
        expected = (corrected - drift).square().mean().item() * ((s[5] - s[4]).item() / 2) ** 2
        self.assertAlmostEqual(recorder.stale_sum[3, 3, 2], expected, places=9)

    def test_full_schedule_roundtrip(self):
        recorder = Recorder({})
        for seed in (0, 1):
            _, calls, _ = simulate(recorder, 50, seed)
            self.assertEqual(calls, 50)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "costs.json"
            costs = recorder.save(path, {})
            self.assertTrue(np.any(costs.stale > 0))
            self.assertEqual(np.count_nonzero(costs.post[:, 1]), 0)
            for variant in ("idea2", "idea4", "seapost_base"):
                adapter = Adapter(
                    {"method": {"params": {"variant": variant, "idea4_profile": path, "profile_path": path}}}
                )
                first, calls, result = simulate(adapter, 50, 1)
                self.assertEqual(calls, 16)
                self.assertEqual(result["smoothed_steps"], 34)
                anchors = result["refresh_steps"]
                self.assertEqual(anchors[:7], list(range(1, 8)))
                self.assertEqual(anchors[-1], 50)
                if variant != "seapost_base":
                    self.assertLessEqual(max(np.diff(anchors)), 8)
                simulate(adapter, 50, 2)
                again, _, metrics = simulate(adapter, 50, 1)
                self.assertTrue(torch.equal(first, again))
                self.assertEqual(result, metrics)
